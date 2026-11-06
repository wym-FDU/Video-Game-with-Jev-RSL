"""Live viewer: watch real-time Tetris / Backgammon played by a selectable engine.

    python -m jev_arena.web.server [--port 8765]

Stdlib only (``http.server`` + Server-Sent Events). Binds 127.0.0.1 only and has
NO authentication: anyone with a shell on this machine can drive it. Requests
whose Host header is not localhost / 127.0.0.1 are rejected (DNS-rebinding
guard) and POSTs must be ``application/json`` (no cross-site form posts).

One game runs at a time: a new start stops the old one and waits for its thread
to exit; if the old thread is still inside a slow decide call after ``JOIN_S``
seconds the start is refused with 409 (so two games never share an engine, e.g.
the cached, non-thread-safe MLX LLM). Endpoints:

- ``GET /``, ``GET /static/{app.js,style.css}``: the page
- ``GET /api/config``: engines, levels, clocks, latency modes, current champions
- ``GET /api/state``: latest frame (polling)
- ``GET /api/stream``: Server-Sent Events, one ``data:`` JSON frame per decision
- ``POST /api/start`` ``{"game", "engine", "level", "seed", "pace_ms", "latency", "move_time_ms", "jev_view"}``
- ``POST /api/stop``

Latency: ``live`` = measured wall time of each decide call on this (possibly
loaded) machine; ``trace`` = sampled from the E1 *wall-time* trace
(``common.TraceLatency``; same clock for every engine, see experiments/demo.py).
The Jev panel is a *shadow* call (not charged to the game) so its typed answer
can be shown whatever engine is playing; for engine ``jev`` it is the engine's own
answer. The champion is reloaded at every start, so the newest generation shows up.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

from ..games import backgammon as bg
from ..games import tetris as tt

STATIC = Path(__file__).resolve().parent / "static"
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
         "/static/style.css": ("style.css", "text/css; charset=utf-8")}
TETRIS_ENGINES = ("jev", "el-tetris", "deep", "router:deep:0.4", "router:deep:0.7", "llm-1.5b")
BG_ENGINES = ("jev",)                       # player 0; player 1 is always the heuristic
LEVELS = (0, 5, 8, 10, 13, 16, 19)
MOVE_CLOCKS = (None, 250, 1000)
HOST = "127.0.0.1"
MAX_BODY = 4096
JOIN_S = 5.0
TRACE_METRIC = "wall"


class Busy(RuntimeError):
    """The previous game's thread has not exited yet (slow decide call in flight)."""


# ------------------------------------------------------------------ engines

class EngineCache:
    """LLMs are loaded once and kept; everything else (incl. Jev, to pick up the newest
    champion) is rebuilt per game."""

    def __init__(self) -> None:
        self._keep: dict[tuple[str, str], Any] = {}

    def get(self, game: str, name: str, latency: str = "live") -> Any:
        from ..experiments import common as C
        if latency == "trace":
            from ..experiments.demo import load_metric_traces
            traces, _, _ = load_metric_traces(None, TRACE_METRIC)
            return C.traced_engine(game, name, traces.get(game, {}), seed=0)
        key = (game, name)
        if key in self._keep:
            return self._keep[key]
        eng = C.make_engine(game, name)
        if name.startswith("llm"):
            self._keep[key] = eng
        return eng


def _jev_view_tetris(res: Any, obs: Mapping[str, Any], top_k: int = 5) -> dict[str, Any]:
    a = res.answers["action"]
    labels = {o["id"]: o["label"] for o in obs["options"]}
    top = sorted(a.probabilities.items(), key=lambda kv: -kv[1])[:top_k]
    out: dict[str, Any] = {"choice": a.choice, "confidence": a.confidence, "n_options": len(a.probabilities),
                           "top": [{"id": k, "label": labels.get(k, k), "p": p} for k, p in top]}
    if "danger" in res.answers:
        out["danger"] = res.answers["danger"].noul
    if "health" in res.answers:
        h = res.answers["health"]
        out["health"] = {k: h.probabilities[k] for k in tt.HEALTH_LEVELS}
        out["health_score"] = h.score
    return out


def _player0(obs: Mapping[str, Any]) -> tuple:
    pos = bg.position_from_observation(obs)
    return pos if obs.get("to_move", 0) == 0 else bg.flip(pos)


def bg_board(obs: Mapping[str, Any]) -> dict[str, Any]:
    """Player-0 fixed view: points[i] for point i+1 (> 0 navy / player 0, < 0 orange)."""
    p = _player0(obs)
    pm, po = bg.pip_counts(p)
    return {"points": [int(v) for v in p[1:25]], "bar": [int(p[bg.BAR]), int(p[bg.OPP_BAR])],
            "off": [int(p[bg.OFF]), int(p[bg.OPP_OFF])], "pips": [pm, po]}


# ------------------------------------------------------------------- runner

class GameRunner:
    """Runs at most one game in a background thread and publishes frames."""

    def __init__(self, engines: EngineCache | None = None) -> None:
        self.engines = engines or EngineCache()
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.seq = 0
        self.frame: dict[str, Any] = {"seq": 0, "status": "idle"}

    # -- publication
    def publish(self, frame: dict[str, Any], token: threading.Event | None = None) -> None:
        """Publish a frame; frames from a superseded run (``token`` is not the current
        run's stop event, e.g. a slow LLM call that returned after a restart) are dropped."""
        with self._cond:
            if token is not None and token is not self._stop:
                return
            self.seq += 1
            self.frame = {**frame, "seq": self.seq, "time": time.time()}
            self._cond.notify_all()

    def wait(self, after: int, timeout: float) -> dict[str, Any] | None:
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after, timeout)
            return self.frame if self.seq > after else None

    def snapshot(self) -> dict[str, Any]:
        with self._cond:
            return dict(self.frame)

    # -- control
    def start(self, cfg: dict[str, Any], join_s: float = JOIN_S) -> None:
        """Stop the current game and start ``cfg``; raises :class:`Busy` if the old
        thread is still running after ``join_s`` (never two games at once)."""
        with self._lock:
            self.stop(join_s)
            if self._thread is not None and self._thread.is_alive():
                raise Busy("previous game is still finishing a decision; retry in a few seconds")
            self._stop = threading.Event()
            target = self._tetris if cfg["game"] == "tetris" else self._backgammon
            self._thread = threading.Thread(target=self._guard, args=(target, cfg, self._stop), daemon=True)
            self._thread.start()

    def stop(self, join_s: float = JOIN_S) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(join_s)

    def _guard(self, fn, cfg: dict[str, Any], stop: threading.Event) -> None:
        try:
            self.publish({"status": "loading", "game": cfg["game"], "config": cfg}, stop)
            fn(cfg, stop)
        except Exception as e:                       # surface to the page, keep the server up
            self.publish({"status": "error", "game": cfg["game"], "config": cfg,
                          "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)}, stop)

    @staticmethod
    def _pace(t0: float, pace_ms: float, stop: threading.Event) -> None:
        stop.wait(max(0.0, pace_ms / 1000.0 - (time.perf_counter() - t0)))

    # -- games
    def _tetris(self, cfg: dict[str, Any], stop: threading.Event) -> None:
        from ..experiments import common as C
        name = cfg["engine"]
        eng = self.engines.get("tetris", name, cfg["latency"])
        jev = (eng if name == "jev" and cfg["latency"] == "live" else self.engines.get("tetris", "jev")) \
            if cfg["jev_view"] else None
        info = C.engine_info(eng)
        model = C.engine_info(jev) if jev is not None else None
        s = tt.TetrisSession(cfg["seed"], level=cfg["level"], realtime=True, max_pieces=cfg["max_pieces"])
        lat_hist: list[float] = []
        reasons: dict[str, int] = {}
        n_esc = 0
        while not s.done and not stop.is_set():
            t0 = time.perf_counter()
            obs = s.observation()
            st = dict(obs, _session=s)
            own = name == "jev" or name.startswith("router")
            qs = tt.tetris_questions(obs) if own else tt.tetris_questions(obs, ("action",))
            res, wall, cpu = C.timed_decide(eng, st, qs)
            lat = float(res.meta.get("sim_latency_ms", wall)) if res.meta else wall
            view = None
            if jev is not None:
                jr = res if jev is eng else jev.decide(st, tt.tetris_questions(obs))
                view = _jev_view_tetris(jr, obs)
            opts = {o.id: o.payload for o in s.legal_options()}
            stepinfo = s.step(res.choice("action"), lat).info
            pl = opts.get(stepinfo["executed"])
            cells = [[c, y] for c, y in ([(pl.bx + cx, pl.by - cy) for cx, cy in tt.ROTATIONS[obs["current"]][pl.rot]]
                                         if pl is not None else [])]
            lat_hist.append(lat)
            reasons[stepinfo["reason"]] = reasons.get(stepinfo["reason"], 0) + 1
            router = None
            if name.startswith("router"):
                n_esc += bool(res.meta.get("escalated"))
                router = {"escalated": bool(res.meta.get("escalated")), "confidence": res.meta.get("confidence"),
                          "tau": res.meta.get("tau"), "skipped_for_deadline": bool(res.meta.get("skipped_for_deadline")),
                          "escalation_rate": n_esc / len(lat_hist)}
            self.publish({
                "status": "done" if s.done else "running", "game": "tetris", "config": cfg,
                "engine": info, "model": model,
                "board": {"rows": obs["rows"][:tt.VISIBLE], "width": tt.W, "height": tt.VISIBLE,
                          "cells": cells, "current": obs["current"], "preview": obs["preview"]},
                "decision": {"reason": stepinfo["reason"], "latency_ms": lat, "wall_ms": wall, "cpu_ms": cpu,
                             "target": stepinfo["target"], "executed": stepinfo["executed"],
                             "time_to_lock_ms": obs["time_to_lock_ms"], "skipped_call": bool(res.meta.get("skipped_call")),
                             "latency_mode": cfg["latency"], "metric": "wall"},
                "jev": view, "router": router,
                "totals": {"lines": s.lines, "points": s.points, "pieces": s.pieces, "level": s.level,
                           "topped_out": s.topped_out, "reasons": reasons},
                "latency_hist": lat_hist[-80:]}, stop)
            self._pace(t0, cfg["pace_ms"], stop)
        if stop.is_set():
            self.publish({**self.snapshot(), "status": "stopped"}, stop)

    def _backgammon(self, cfg: dict[str, Any], stop: threading.Event) -> None:
        from ..experiments import common as C
        eng0 = self.engines.get("backgammon", cfg["engine"], cfg["latency"])
        eng1 = C.make_engine("backgammon", "heuristic")
        engines = (eng0, eng1)
        names = (cfg["engine"], "heuristic")
        s = bg.BackgammonSession(cfg["seed"], move_time_ms=cfg["move_time_ms"])
        lat_hist: dict[str, list[float]] = {"0": [], "1": []}
        reasons: dict[str, int] = {}
        while not s.done and not stop.is_set():
            t0 = time.perf_counter()
            opts = s.legal_options()
            obs = s.observation()
            mover = s.to_move
            view, lat, wall = None, 0.0, 0.0
            if len(opts) == 1:
                mv = opts[0].id
            else:
                res, wall, _ = C.timed_decide(engines[mover], obs, bg.make_questions(opts))
                lat = float(res.meta.get("sim_latency_ms", wall)) if res.meta else wall
                mv = res.choice("action")
                if mover == 0 and "win" in res.answers:
                    a = res.answers["action"]
                    top = sorted(a.probabilities.items(), key=lambda kv: -kv[1])[:5]
                    view = {"choice": a.choice, "confidence": a.confidence, "n_options": len(a.probabilities),
                            "top": [{"id": k, "label": k, "p": p} for k, p in top],
                            "win": res.answers["win"].noul,
                            "outcome": dict(res.answers["outcome"].probabilities)}
                lat_hist[str(mover)].append(lat)
            before = bg_board(obs)
            info = s.step(mv, lat).info
            reasons[info["reason"]] = reasons.get(info["reason"], 0) + 1
            self.publish({
                "status": "done" if s.done else "running", "game": "backgammon", "config": cfg,
                "engine": C.engine_info(eng0), "players": list(names),
                "board": before, "dice": obs["dice"], "to_move": mover, "turn": obs["turn"],
                "decision": {"move": info["move"], "reason": info["reason"], "latency_ms": lat, "wall_ms": wall,
                             "player": mover, "n_options": len(opts), "latency_mode": cfg["latency"],
                             "metric": "wall"},
                "jev": view, "result": s.result, "totals": {"reasons": reasons, "turns": s.turn},
                "latency_hist": {k: v[-60:] for k, v in lat_hist.items()}}, stop)
            self._pace(t0, cfg["pace_ms"] if len(opts) > 1 else cfg["pace_ms"] / 3, stop)
        if stop.is_set():
            self.publish({**self.snapshot(), "status": "stopped"}, stop)


# ------------------------------------------------------------------ config

def parse_start(body: Mapping[str, Any], traces_available: bool) -> dict[str, Any]:
    """Validate a /api/start body (allow-lists and bounded ints); raises ValueError."""
    game = body.get("game", "tetris")
    if game not in ("tetris", "backgammon"):
        raise ValueError("game must be tetris or backgammon")
    engines = TETRIS_ENGINES if game == "tetris" else BG_ENGINES
    engine = body.get("engine", "jev")
    if engine not in engines:
        raise ValueError(f"engine must be one of {engines}")
    latency = body.get("latency", "live")
    if latency not in ("live", "trace") or (latency == "trace" and not traces_available):
        raise ValueError("latency must be 'live' (or 'trace' once results/latency_traces.json exists)")

    def bounded(key: str, default: int, lo: int, hi: int) -> int:
        v = body.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= int(v) <= hi:
            raise ValueError(f"{key} must be a number in [{lo}, {hi}]")
        return int(v)

    mt = body.get("move_time_ms", 1000)
    if mt not in MOVE_CLOCKS:
        raise ValueError(f"move_time_ms must be one of {MOVE_CLOCKS}")
    return {"game": game, "engine": engine, "latency": latency,
            "level": bounded("level", 19, 0, 29), "seed": bounded("seed", 0, 0, 2 ** 31 - 1),
            "pace_ms": bounded("pace_ms", 150 if game == "tetris" else 500, 0, 5000),
            "max_pieces": bounded("max_pieces", 500, 1, 5000), "move_time_ms": mt,
            "jev_view": bool(body.get("jev_view", True))}


def config_doc() -> dict[str, Any]:
    from ..experiments import common as C
    try:
        runs = C.latest_runs()
    except Exception as e:                           # registry mid-write etc.
        runs = {"error": str(e)}
    return {"tetris": {"engines": list(TETRIS_ENGINES), "levels": list(LEVELS)},
            "backgammon": {"engines": list(BG_ENGINES), "opponent": "heuristic", "move_clocks": list(MOVE_CLOCKS)},
            "latency_modes": ["live"] + (["trace"] if traces_available() else []),
            "runs": runs, "loadavg": list(os.getloadavg())}


def traces_available() -> bool:
    from ..experiments import common as C
    return C.traces_path(False).exists() or C.traces_path(True).exists()


# ------------------------------------------------------------------- HTTP

def to_json(obj: Any) -> str:
    """Strict JSON for the browser: non-finite floats -> null, unknown types -> str."""
    def clean(x: Any) -> Any:
        if isinstance(x, float):
            return x if math.isfinite(x) else None
        if isinstance(x, Mapping):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    return json.dumps(clean(obj), allow_nan=False, default=str)


class Handler(BaseHTTPRequestHandler):
    server: "ViewerServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:   # quiet unless --verbose
        if self.server.verbose:
            super().log_message(fmt, *args)

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def _send(self, code: int, body: bytes, ctype: str, extra: Mapping[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, to_json(obj).encode(), "application/json")

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._json({"error": "bad host"}, HTTPStatus.FORBIDDEN)
        path = self.path.split("?", 1)[0]
        if path in FILES:
            fn, ctype = FILES[path]
            return self._send(200, (STATIC / fn).read_bytes(), ctype)
        if path == "/api/config":
            return self._json(config_doc())
        if path == "/api/state":
            return self._json(self.server.runner.snapshot())
        if path == "/api/stream":
            return self._stream()
        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._json({"error": "bad host"}, HTTPStatus.FORBIDDEN)
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            return self._json({"error": "Content-Type must be application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        raw = (self.headers.get("Content-Length") or "0").strip()
        if not raw.isdigit():                        # rejects '-1', 'abc', '1e3', ...
            self.close_connection = True             # body length unknown: do not reuse the socket
            return self._json({"error": "bad Content-Length"}, HTTPStatus.BAD_REQUEST)
        n = int(raw)
        if n > MAX_BODY:
            self.close_connection = True
            return self._json({"error": "body too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except ValueError as e:
            return self._json({"error": f"bad JSON: {e}"}, HTTPStatus.BAD_REQUEST)
        path = self.path.split("?", 1)[0]
        if path == "/api/start":
            try:
                cfg = parse_start(body, traces_available())
            except ValueError as e:
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            try:
                self.server.runner.start(cfg)
            except Busy as e:
                return self._json({"error": str(e)}, HTTPStatus.CONFLICT)
            return self._json({"ok": True, "config": cfg})
        if path == "/api/stop":
            self.server.runner.stop()
            return self._json({"ok": True})
        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _stream(self) -> None:
        """SSE: replay the current frame, then one event per new frame; ': ping' every 15 s."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        runner, last = self.server.runner, -1
        try:
            while not self.server.closing.is_set():
                fr = runner.wait(last, 15.0)
                if fr is None:
                    self.wfile.write(b": ping\n\n")
                else:
                    last = fr["seq"]
                    data = to_json(fr)
                    self.wfile.write(f"id: {last}\ndata: {data}\n\n".encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ValueError):
            pass


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int = 8765, verbose: bool = False, runner: GameRunner | None = None):
        super().__init__((HOST, port), Handler)        # localhost only, by construction
        self.runner = runner or GameRunner()
        self.verbose = verbose
        self.closing = threading.Event()

    def shutdown(self) -> None:
        self.closing.set()
        self.runner.stop()
        with self.runner._cond:
            self.runner._cond.notify_all()
        super().shutdown()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="JEV-Arena live viewer (localhost only, unauthenticated)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    srv = ViewerServer(args.port, args.verbose)
    print(f"JEV-Arena viewer on http://{HOST}:{srv.server_address[1]}/\n"
          "WARNING: bound to 127.0.0.1 only and UNAUTHENTICATED - do not expose or port-forward it.",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.closing.set()
        srv.runner.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
