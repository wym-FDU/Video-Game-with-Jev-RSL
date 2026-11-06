"""E1 latency: per-decision ``decide()`` latency of every engine on both games.

States come from realistic play and are sampled once per game (seeds
``common.latency_seeds``, disjoint from all RSL / eval seeds):

- Tetris: El-Tetris turn-based play, alternating clean games (``TetrisSession``,
  300 pieces) and GarbageBench games (``GarbageSession``); every 17th piece, at
  most 15 states per game.
  Each state keeps a snapshot of its session so engines get ``state['_session']``
  exactly as in ``tetris.play_episode`` (cached options, 7-bag history).
- Backgammon: ``BackgammonHeuristic`` self-play, non-forced turns, every 3rd
  decision. As in ``backgammon.play_game`` the session has already generated the
  moves (``legal_moves_cached`` is warm) before ``decide``.

Every engine visits its states in the same seeded random order
(``eval_order``), so a time-capped (truncated) engine is measured on a random
subset rather than on the last games' states missing.

Questions are the harness defaults (Tetris action/danger/health, Backgammon
action/win/outcome). Each engine gets 2 untimed warm-up decisions (LLMs:
``warmup()``, i.e. model load + system-prompt prefill) and is then timed with
``common.timed_decide`` on N states (fast engines: full 300 / quick 60; LLMs:
60 / 10, an evenly spaced subset). Wall and process-CPU time are both recorded,
plus ``os.getloadavg()`` before / after each engine. A per-engine time cap
(``--max-seconds``; quick 60 s) truncates very slow engines (``truncated``).

Option generation ("cold path"): ``optgen_ms`` per state = uncached
``enumerate_placements`` (Tetris) / ``legal_moves`` (Backgammon). The cold
trace of an engine is ``decide + optgen`` per state (what a system that has to
enumerate the moves itself pays); ``--cold-path`` makes it the replayed trace.

Anytime engines (Backgammon ``search2``, ``jev-2ply``) cut their search at
``time_fraction`` x the move clock, so they are measured without a clock
(key ``<engine>``, full-depth cost) and with each ``--bg-clocks`` clock (key
``<engine>@<ms>``). By default (``--budget-clock cpu``) the clocked search runs
its budget on the process CPU clock, exactly as E6 plays anytime engines
(``e6_blitz.cpu_clock_search``), so ``@<ms>`` keys are CPU time like the
unclocked keys. They are descriptive (how much a clocked search costs); E6 runs
anytime engines live on that CPU clock and does not replay them.

Trace metric (``--trace-metric``): the machine is heavily loaded, so wall time
is inflated by waiting for a core. ``auto`` (default) replays process CPU time
for every CPU-bound engine (single-threaded numpy / python; ~ wall time on an
idle machine) and loaded wall time for the LLMs (their GPU work is not process
CPU time; the shared GPU is contended by other jobs, which loadavg does not
show, so LLM traces are an upper bound). The per-key metric is saved in
``metrics`` (and ``sources``); label LLM latencies as loaded wall time.
``wall`` / ``cpu`` force one metric. Both raw series are always saved.

Sessions: every run is one measurement session. ``--repeat`` appends a new
session to the existing results instead of replacing them, so sessions taken
under different load can be compared (``session_comparison``). A ``--games`` /
``--engines`` subset run always appends (implicit ``--repeat``), so it never
drops the other engines' traces from ``latency_traces.json``. For each key the
replayed trace comes from the session with the lowest mean 1-min load average
during that engine (``--trace-session min-load``, or ``latest`` / ``first``).

Outputs
-------
results[/quick]/e1_latency.json       sessions (raw samples, summaries, loadavg), comparison
results[/quick]/latency_traces.json   {"traces": {game: {key: [ms]}}, "samples": {"game:key": [ms]},
                                       "traces_wall"/"traces_cpu"/"traces_cold", "sources", "metrics", ...}
figures/e1_latency.png/.pdf           log-scale box/strip per engine, deadlines as reference lines

CLI: ``python -m jev_arena.experiments.e1_latency [--quick] [--repeat] [--games ..] [--engines ..]``.
Expected time on the loaded M4 (load ~100): quick ~8-10 min, full ~1.5-2.5 h
(dominated by deep-wide, the 7B LLM and unbounded backgammon search).
"""
from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from . import common as C

NAME = "e1_latency"
TETRIS = ("random", "el-tetris", "search2", "deep", "deep-wide", "jev", "llm-1.5b", "llm-7b")
BACKGAMMON = ("random", "heuristic", "search2", "jev", "jev-2ply", "llm-1.5b", "llm-7b")
ENGINES = {"tetris": TETRIS, "backgammon": BACKGAMMON}
ANYTIME = {"backgammon": ("search2", "jev-2ply")}     # wall-clock budgeted by the move clock
DEFAULT_BG_CLOCKS = (1000.0, 250.0)
TETRIS_LEVELS = (0, 19, 29)                            # time-to-lock reference lines
N_STATES = {False: (300, 60), True: (60, 10)}          # quick -> (fast engines, LLMs)


def is_llm(name: str) -> bool:
    return name.startswith("llm-")


def trace_key(name: str, clock: float | None) -> str:
    return name if clock is None else f"{name}@{clock:g}"


# ------------------------------------------------------------------ states

@dataclass
class LatState:
    """One sampled decision point (JSON observation + what the harness would pass)."""
    game: str
    obs: dict
    kind: str                      # 'clean' / 'garbage' (Tetris), 'selfplay' (Backgammon)
    seed: int
    session: Any = None            # Tetris: session snapshot for state['_session']
    optgen_ms: float = 0.0
    optgen_cpu_ms: float = 0.0

    def request(self, clock: float | None = None, heads: bool = True) -> tuple[dict, dict]:
        """(state, questions) exactly as the game harness builds them."""
        if self.game == "tetris":
            from ..games.tetris import tetris_questions
            state = dict(self.obs)
            qs = tetris_questions(state, ("action", "danger", "health") if heads else ("action",))
            state["_session"] = self.session
            return state, qs
        from ..games.backgammon import legal_moves_cached, make_questions, position_from_observation
        from ..games.base import Option
        state = {**self.obs, "move_time_ms": clock}
        legal_moves_cached(position_from_observation(state), *self.obs["dice"])   # warm, as in play_game
        opts = [Option(o["id"], o["label"]) for o in self.obs["options"]]
        return state, make_questions(opts, heads)


def _timed(fn: Any, *a: Any) -> tuple[float, float]:
    w, c = time.perf_counter(), time.process_time()
    fn(*a)
    return (time.perf_counter() - w) * 1e3, (time.process_time() - c) * 1e3


def sample_tetris(n: int, seeds: Sequence[int], stride: int | tuple[int, int] = 17, per_episode: int = 15,
                  max_pieces: int = 300) -> list[LatState]:
    """n states from El-Tetris turn-based play (every ``stride``-th piece, at most
    ``per_episode`` per game); even episodes clean, odd GarbageBench. ``stride`` may be
    a (clean, garbage) pair: clean games run ``max_pieces`` pieces, GarbageBench games
    end much earlier, so a per-kind stride spreads the states over each game."""
    s_clean, s_garb = stride if isinstance(stride, tuple) else (stride, stride)
    from ..engines.heuristic_tetris import TetrisElTetris
    from ..games.tetris import TetrisSession, enumerate_placements, tetris_questions
    from ..rsl.tetris_rsl import GarbageSession
    ref, out = TetrisElTetris(), []
    for k, sd in enumerate(seeds):
        garbage = k % 2 == 1
        s = GarbageSession(sd) if garbage else TetrisSession(sd, realtime=False, max_pieces=max_pieces)
        n0, st = len(out), s_garb if garbage else s_clean
        while not s.done and len(out) < n and len(out) - n0 < per_episode:
            obs = s.observation()
            if s.pieces % st == st // 2 and obs["options"]:
                w, c = _timed(enumerate_placements, s.rows, s.current)
                out.append(LatState("tetris", obs, "garbage" if garbage else "clean", sd,
                                    copy.deepcopy(s), w, c))
            state = {**obs, "_session": s}
            s.step(ref.decide(state, tetris_questions(obs, ("action",))).choice(), 0.0)
        if len(out) >= n:
            return out
    raise ValueError(f"only {len(out)} tetris states from {len(seeds)} seeds")


def sample_backgammon(n: int, seeds: Sequence[int], stride: int = 3,
                      per_episode: int | None = None) -> list[LatState]:
    """n non-forced positions from heuristic self-play (no clock): every ``stride``-th
    non-forced decision of a game, at most ``per_episode`` per game."""
    from ..engines.heuristic_backgammon import BackgammonHeuristic
    from ..games.backgammon import BackgammonSession, legal_moves, make_questions
    ref, out = BackgammonHeuristic(), []
    for sd in seeds:
        s, n0, k = BackgammonSession(sd, move_time_ms=None), len(out), 0
        while not s.done and len(out) < n and (per_episode is None or len(out) - n0 < per_episode):
            opts = s.legal_options()
            if len(opts) == 1:
                s.step(opts[0].id, 0.0)
                continue
            obs = s.observation()
            k += 1
            if k % stride == 0:
                w, c = _timed(legal_moves, s.pos, *s.dice)
                out.append(LatState("backgammon", obs, "selfplay", sd, None, w, c))
            s.step(ref.decide(obs, make_questions(opts, heads=False)).choice(), 0.0)
        if len(out) >= n:
            return out
    raise ValueError(f"only {len(out)} backgammon states from {len(seeds)} seeds")


def sample_states(game: str, n: int, seeds: Sequence[int] | None = None, **kw: Any) -> list[LatState]:
    """n states of ``game`` (default seeds: ``common.latency_seeds``); ``kw`` go to the sampler."""
    seeds = list(seeds) if seeds is not None else C.latency_seeds(game, 2000)
    return sample_tetris(n, seeds, **kw) if game == "tetris" else sample_backgammon(n, seeds, **kw)


def eval_order(idx: Sequence[int], seed: int = 0) -> list[int]:
    """``idx`` in a seeded random order, so that a time-capped prefix is a random subset
    (states are generated game by game; a plain prefix would be a few early positions)."""
    out = [int(i) for i in idx]
    np.random.default_rng(seed).shuffle(out)
    return out


def subset(n_total: int, n: int) -> list[int]:
    """n evenly spaced indices in range(n_total) (all if n >= n_total)."""
    if n >= n_total:
        return list(range(n_total))
    return sorted({int(round(x)) for x in np.linspace(0, n_total - 1, n)})


# ---------------------------------------------------------------- measure

def unload_llms() -> None:
    """Free loaded mlx models (keeps memory modest between LLM sizes)."""
    from ..engines import llm_mlx
    llm_mlx._MODELS.clear()
    gc.collect()
    try:
        import mlx.core as mx
        (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
    except Exception:       # noqa: BLE001 - best effort only
        pass


def measure_engine(engine: Any, states: Sequence[LatState], idx: Sequence[int], *,
                   clock: float | None = None, max_seconds: float | None = None,
                   n_warmup: int = 2, budget_clock: str = "cpu", order_seed: int | None = 0
                   ) -> dict[str, Any]:
    """Time ``engine.decide`` on ``states[i] for i in idx``; raw samples + summaries.

    ``idx`` is visited in a seeded random order (``order_seed``; None = as given), so a
    time-capped run measures a random subset. With a ``clock``, ``budget_clock='cpu'``
    runs the anytime search budget on the process CPU clock (``e6_blitz.cpu_clock_search``,
    as E6 plays it), so the clocked key is on the same CPU-time basis as the other
    CPU-bound engines; 'wall' = the native wall-clock budget (inflated by load)."""
    import contextlib
    if order_seed is not None:
        idx = eval_order(idx, order_seed)
    ctx: Any = contextlib.nullcontext
    if clock is not None and budget_clock == "cpu":
        from .e6_blitz import cpu_clock_search
        ctx = cpu_clock_search
    t0 = time.perf_counter()
    if hasattr(engine, "warmup"):
        engine.warmup()                                   # LLM: load + prefill (untimed)
        n_warmup = 0
    for i in idx[:n_warmup]:
        with ctx():
            engine.decide(*states[i].request(clock))
    warm_s = time.perf_counter() - t0
    la0, m0 = list(os.getloadavg()), C.machine_info()["timestamp"]
    wall, cpu, used, gen_tok, parse_ok, invalid = [], [], [], [], [], 0
    t1 = time.perf_counter()
    truncated = False
    for i in idx:
        if max_seconds is not None and time.perf_counter() - t1 > max_seconds and len(used) >= 5:
            truncated = True
            break
        state, qs = states[i].request(clock)
        with ctx():
            res, w, c = C.timed_decide(engine, state, qs)
        wall.append(w)
        cpu.append(c)
        used.append(int(i))
        ch = res.choice("action")
        invalid += ch not in qs["action"].options
        if "parse_ok" in (res.meta or {}):
            parse_ok.append(bool(res.meta["parse_ok"]))
            gen_tok.append(int(res.meta.get("generated_tokens", 0)))
    la1 = list(os.getloadavg())
    rec: dict[str, Any] = {
        "n": len(wall), "n_requested": len(idx), "truncated": truncated, "clock_ms": clock,
        "budget_clock": budget_clock if clock is not None else None,
        "wall": C.lat_summary(wall), "cpu": C.lat_summary(cpu), "wall_ms": wall, "cpu_ms": cpu,
        "state_idx": used, "invalid_choices": invalid,
        "loadavg_before": la0, "loadavg_after": la1, "load_mean": (la0[0] + la1[0]) / 2,
        "started": m0, "measure_s": time.perf_counter() - t1, "warmup_s": warm_s,
        "info": C.engine_info(engine),
    }
    if parse_ok:
        rec["llm"] = {"parse_rate": float(np.mean(parse_ok)), "mean_generated_tokens": float(np.mean(gen_tok))}
    return rec


def jobs(games: Sequence[str], engines: Sequence[str] | None, clocks: Sequence[float]
         ) -> list[tuple[str, str, float | None]]:
    """(game, engine, clock) jobs; non-LLM first, then each LLM size for both games."""
    out = []
    for g in games:
        for e in ENGINES[g]:
            if engines and e not in engines or is_llm(e):
                continue
            out.append((g, e, None))
            if e in ANYTIME.get(g, ()):
                out.extend((g, e, c) for c in clocks)
    for e in dict.fromkeys(e for g in games for e in ENGINES[g] if is_llm(e)):
        if not engines or e in engines:
            out.extend((g, e, None) for g in games if e in ENGINES[g])
    return out


def run_session(games: Sequence[str], engines: Sequence[str] | None, quick: bool, *, seed: int = 0,
                clocks: Sequence[float] = DEFAULT_BG_CLOCKS, max_seconds: float | None = None,
                runs: Mapping[str, str | None] | None = None, n_fast: int | None = None,
                n_llm: int | None = None, budget_clock: str = "cpu", log: Any = print) -> dict[str, Any]:
    """One measurement session over all jobs (see module docstring)."""
    nf, nl = N_STATES[quick]
    nf, nl = n_fast or nf, n_llm or nl
    runs = runs or {}
    m_start = C.machine_info()
    states = {g: sample_states(g, max(nf, nl)) for g in games}
    st_info = {}
    for g, sts in states.items():
        info: dict[str, Any] = {"n": len(sts), "seeds": sorted({s.seed for s in sts}),
                                "kinds": {k: sum(s.kind == k for s in sts) for k in {s.kind for s in sts}},
                                "optgen_ms": [s.optgen_ms for s in sts],
                                "optgen_cpu_ms": [s.optgen_cpu_ms for s in sts],
                                "optgen": C.lat_summary([s.optgen_cpu_ms for s in sts]),
                                "n_options": C.lat_summary([len(s.obs["options"]) for s in sts])}
        if g == "tetris":
            from ..games.tetris import gravity_ms
            drop = float(np.median([s.obs["drop_rows"] for s in sts]))
            lock = float(sts[0].obs["lock_delay_ms"])
            info["drop_rows_median"] = drop
            info["time_to_lock_ms"] = {str(lv): drop * gravity_ms(lv) + lock for lv in TETRIS_LEVELS}
        st_info[g] = info
    recs: dict[str, Any] = {}
    prev_llm = None
    for g, name, clock in jobs(games, engines, clocks):
        if is_llm(name) and prev_llm and prev_llm != name:
            unload_llms()
        prev_llm = name if is_llm(name) else prev_llm
        key = f"{g}:{trace_key(name, clock)}"
        idx = subset(len(states[g]), nl if is_llm(name) else nf)
        try:
            eng = C.make_engine(g, name, run=runs.get(g), seed=seed)
            rec = measure_engine(eng, states[g], idx, clock=clock, max_seconds=max_seconds,
                                 budget_clock=budget_clock, order_seed=seed)
        except Exception as ex:      # noqa: BLE001 - record and continue with the other engines
            log(f"  {key:28s} ERROR {type(ex).__name__}: {ex}")
            recs[key] = {"error": f"{type(ex).__name__}: {ex}", "clock_ms": clock}
            continue
        rec.update(game=g, engine=name, key=trace_key(name, clock))
        recs[key] = rec
        w, c = rec["wall"], rec["cpu"]
        log(f"  {key:28s} n={rec['n']:3d} wall med {w['median']:9.2f} p90 {w['p90']:9.2f} | "
            f"cpu med {c['median']:9.2f} p90 {c['p90']:9.2f} ms | load {rec['load_mean']:.0f}"
            + (" (truncated)" if rec["truncated"] else ""))
        del eng
    if prev_llm:
        unload_llms()
    return {"machine_start": m_start, "machine_end": C.machine_info(),
            "config": {"games": list(games), "engines": list(engines or []), "quick": quick, "seed": seed,
                       "bg_clocks": list(clocks), "budget_clock": budget_clock, "max_seconds": max_seconds, "n_fast": nf, "n_llm": nl,
                       "runs": dict(runs)},
            "states": st_info, "engines": recs}


# ------------------------------------------------------------------ traces

def metric_for(name: str, metric: str, clock: float | None = None, budget_clock: str | None = "cpu") -> str:
    """'wall' / 'cpu' for an engine under --trace-metric. auto: CPU time for CPU-bound
    engines, including clocked anytime engines whose budget ran on the CPU clock; wall
    time for LLMs (GPU work is not process CPU time) and for anytime engines measured
    with a wall-clock budget (legacy records without ``budget_clock`` count as wall)."""
    if metric != "auto":
        return metric
    return "wall" if is_llm(name) or (clock is not None and budget_clock != "cpu") else "cpu"


def build_traces(sessions: Sequence[Mapping[str, Any]], metric: str = "auto", pick: str = "min-load",
                 cold: bool = False) -> dict[str, Any]:
    """Trace document (common.load_traces format + flat 'game:key' samples) from sessions."""
    best: dict[str, tuple[int, Mapping[str, Any]]] = {}
    for si, s in enumerate(sessions):
        for k, r in s["engines"].items():
            if "error" in r or not r.get("n"):
                continue
            if k not in best or pick == "latest" or (
                    pick == "min-load" and r["load_mean"] < best[k][1]["load_mean"]):
                best[k] = (si, r)
    doc: dict[str, Any] = {"traces": {}, "samples": {}, "traces_wall": {}, "traces_cpu": {},
                           "traces_cold": {}, "sources": {}, "metrics": {}}
    for k, (si, r) in sorted(best.items()):
        g, key = k.split(":", 1)
        m = metric_for(r["engine"], metric, r.get("clock_ms"), r.get("budget_clock"))
        opt = sessions[si]["states"][g]["optgen_cpu_ms" if m == "cpu" else "optgen_ms"]
        cold_s = [x + opt[i] for x, i in zip(r[f"{m}_ms"], r["state_idx"])]
        for d, xs in (("traces_wall", r["wall_ms"]), ("traces_cpu", r["cpu_ms"]), ("traces_cold", cold_s)):
            doc[d].setdefault(g, {})[key] = list(xs)
        main = cold_s if cold else list(r[f"{m}_ms"])
        doc["traces"].setdefault(g, {})[key] = main
        doc["samples"][k] = main
        doc["metrics"].setdefault(g, {})[key] = m
        doc["sources"][k] = {"session": si, "metric": m, "cold_path": cold, "n": r["n"],
                             "load_mean": r["load_mean"], "median_ms": float(np.median(main)),
                             "info": r["info"]}
    doc["config"] = {"metric": metric, "pick": pick, "cold_path": cold, "n_sessions": len(sessions)}
    doc["note"] = ("'traces' mixes metrics by design (see 'metrics'): CPU-bound engines replay process CPU "
                   "time (~ idle-machine latency); LLMs replay loaded-machine wall time (their GPU time is "
                   "invisible to the CPU clock, and the shared GPU is contended, which loadavg does not "
                   "show), i.e. an upper bound. Label LLM latencies as loaded wall time downstream.")
    return doc


def compare_sessions(sessions: Sequence[Mapping[str, Any]]) -> dict[str, list[dict]]:
    """Per key: one row per session (load, wall / cpu median and p90)."""
    out: dict[str, list[dict]] = {}
    for si, s in enumerate(sessions):
        for k, r in s["engines"].items():
            if "error" in r or not r.get("n"):
                continue
            out.setdefault(k, []).append({"session": si, "load_mean": r["load_mean"], "n": r["n"],
                                          "wall_median": r["wall"]["median"], "wall_p90": r["wall"]["p90"],
                                          "cpu_median": r["cpu"]["median"], "cpu_p90": r["cpu"]["p90"]})
    return out


def summary_table(session: Mapping[str, Any]) -> dict[str, dict]:
    """Compact per-key summary of one session (median / p90 / p99 / mean, wall and CPU)."""
    return {k: ({"error": r["error"]} if "error" in r else
                {"n": r["n"], "load_mean": r["load_mean"],
                 **{f"{m}_{q}": r[m][q] for m in ("wall", "cpu") for q in ("median", "p90", "p99", "mean")}})
            for k, r in session["engines"].items()}


# ------------------------------------------------------------------ figure

def plot(doc: Mapping[str, Any], traces: Mapping[str, Any], quick: bool) -> list:
    """Log-scale box + strip per engine and game: CPU time (dark) next to wall time (light)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from ..viz.style import GREY, TEXT, apply_style, color_for, label_for, lighten, savefig
    apply_style("slide")
    games = [g for g in C.GAMES if any(k.startswith(g + ":") for k in traces["sources"])]
    fig, axes = plt.subplots(1, len(games), figsize=(14, 5.6), squeeze=False,
                             gridspec_kw={"width_ratios": [sum(k.startswith(g + ":") for k in traces["sources"])
                                                           for g in games]})
    rng = np.random.default_rng(0)
    for ax, g in zip(axes[0], games):
        # columns: every engine, each anytime engine followed by its clocked keys (largest clock first)
        cols: list[tuple[str, str, str]] = []                  # (trace key, engine, tick label)
        for e in ENGINES[g]:
            keys = [k.split(":", 1)[1] for k in traces["sources"] if k.startswith(f"{g}:{e}@")]
            for key in ([e] if f"{g}:{e}" in traces["sources"] else []) + sorted(
                    keys, key=lambda k: -float(k.split("@")[1])):
                lab = label_for(e).replace(" (System One)", "")
                if "@" in key:
                    c = float(key.split("@")[1])
                    lab = f"{lab} @{c / 1000:g} s" if c >= 1000 else f"{lab} @{c:g} ms"
                cols.append((key, e, lab))
        sess = doc["sessions"]
        for x, (key, e, _) in enumerate(cols):
            src = traces["sources"][f"{g}:{key}"]
            r = sess[src["session"]]["engines"][f"{g}:{key}"]
            series = [("wall", r["wall_ms"])] if is_llm(e) else [("cpu", r["cpu_ms"]), ("wall", r["wall_ms"])]
            for j, (m, xs) in enumerate(series):
                pos = x if len(series) == 1 else x + (j - 0.5) * 0.36
                col = color_for(e) if m == "cpu" else lighten(color_for(e), 0.55)    # LLM: wall -> light
                xs = np.maximum(np.asarray(xs, float), 1e-3)
                ax.boxplot([xs], positions=[pos], widths=0.3, whis=(5, 95), showfliers=False,
                           patch_artist=True, medianprops={"color": TEXT, "linewidth": 1.4},
                           boxprops={"facecolor": lighten(col, 0.35), "edgecolor": col},
                           whiskerprops={"color": col}, capprops={"color": col})
                ax.scatter(pos + rng.uniform(-0.1, 0.1, xs.size), xs, s=5, color=col, alpha=0.35,
                           linewidths=0, zorder=3)
        ax.set_yscale("log")
        names = [c[0] for c in cols]
        ax.set_xticks(range(len(cols)), [c[2] for c in cols], rotation=30, ha="right")
        ax.set_xlim(-0.6, len(cols) - 0.4)
        if g == "tetris":
            ttl = next((s["states"]["tetris"] for s in reversed(doc["sessions"]) if "tetris" in s["states"]), {}).get("time_to_lock_ms", {})
            lines = [(v, f"lock, level {lv}") for lv, v in ttl.items()]
        else:
            clk = sorted({float(k.split("@")[1]) for k in names if "@" in k})
            lines = [(c, f"{c / 1000:g} s clock" if c >= 1000 else f"{c:g} ms clock") for c in clk]
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, 5e-3), max([hi] + [v * 2 for v, _ in lines]))
        lines.sort()
        for k, (v, lab) in enumerate(lines):
            below = k + 1 < len(lines) and lines[k + 1][0] / v < 2.0      # next line close above
            ax.axhline(v, color=GREY, lw=1.0, ls=(0, (4, 3)), zorder=1)
            ax.text(len(names) - 0.45, v / 1.12 if below else v * 1.12, lab, ha="right",
                    va="top" if below else "bottom", fontsize=10, color=GREY)
        ax.set_title("Tetris" if g == "tetris" else "Backgammon")
    axes[0][0].set_ylabel("decide() latency (ms, log)")
    loads = [s["load_mean"] for s in traces["sources"].values()]
    fig.legend(handles=[Patch(facecolor=GREY, label="CPU time"),
                        Patch(facecolor=lighten(GREY, 0.55), label="wall time (loaded machine; LLMs: wall only)")]
               + ([Patch(facecolor="none", edgecolor="none", label="@clock: anytime search under that move clock")]
                  if any("@" in k for k in traces["sources"]) else []),
               loc="upper right", ncol=3, fontsize=11, bbox_to_anchor=(1.0, 1.02))
    fig.suptitle(f"Per-decision latency (box 25-75 %, whiskers 5-95 %; load avg ~{np.median(loads):.0f})",
                 x=0.01, ha="left", fontsize=15, fontweight="bold", y=1.03)
    fig.tight_layout()
    return savefig(fig, "e1_latency" + ("_quick" if quick else ""))


# -------------------------------------------------------------------- main

def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--repeat", action="store_true",
                    help="append a new session to existing results (implied by a --games/--engines subset)")
    ap.add_argument("--budget-clock", choices=("cpu", "wall"), default="cpu",
                    help="clock of the anytime backgammon budget in the @<ms> jobs (default cpu, as E6)")
    ap.add_argument("--games", default=",".join(C.GAMES))
    ap.add_argument("--engines", default=None, help="comma list (default: all of E1)")
    ap.add_argument("--bg-clocks", default=",".join(f"{c:g}" for c in DEFAULT_BG_CLOCKS),
                    help="move clocks (ms) for the anytime backgammon engines ('' = none)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="time cap per engine (default: quick 60 s, full 1800 s)")
    ap.add_argument("--trace-metric", choices=("auto", "wall", "cpu"), default="auto")
    ap.add_argument("--trace-session", choices=("min-load", "latest", "first"), default="min-load")
    ap.add_argument("--cold-path", action="store_true", help="replay decide + option generation")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved results")
    a = ap.parse_args(argv)
    if a.plot_only:
        doc = C.load_results(NAME, a.quick)
        print(plot(doc, C.load_results(C.TRACES_NAME, a.quick), a.quick))
        return doc
    games = [g for g in a.games.split(",") if g]
    engines = [e for e in a.engines.split(",") if e] if a.engines else None
    clocks = [float(c) for c in a.bg_clocks.split(",") if c]
    cap = a.max_seconds if a.max_seconds is not None else (60.0 if a.quick else 1800.0)
    if a.live:
        print("note: E1 always measures live latency; --live has no effect", file=sys.stderr)
    # a subset run must not drop the other engines' traces: merge into the existing sessions
    partial = engines is not None or set(games) != set(C.GAMES)
    merge = a.repeat or partial
    if partial and not a.repeat:
        print("note: --games/--engines subset -> appending to the existing sessions (implicit --repeat)",
              file=sys.stderr)
    prev: list = []
    if merge and C.results_path(NAME, a.quick).exists():
        prev = C.load_results(NAME, a.quick).get("sessions", [])
    print(f"E1 latency ({'quick' if a.quick else 'full'}), session {len(prev)}, load {os.getloadavg()[0]:.0f}")
    t0 = time.time()
    sess = run_session(games, engines, a.quick, seed=a.seed, clocks=clocks, max_seconds=cap,
                       runs={"tetris": a.run_tetris, "backgammon": a.run_backgammon}, budget_clock=a.budget_clock)
    sess["id"], sess["elapsed_s"] = len(prev), time.time() - t0
    sessions = prev + [sess]
    tr = build_traces(sessions, a.trace_metric, a.trace_session, a.cold_path)
    doc = {"sessions": sessions, "summary": summary_table(sess),
           "session_comparison": compare_sessions(sessions), "trace_config": tr["config"]}
    cfg = {"games": games, "engines": engines, "quick": a.quick, "seed": a.seed, "bg_clocks": clocks,
           "max_seconds": cap, "trace_metric": a.trace_metric, "trace_session": a.trace_session,
           "cold_path": a.cold_path, "repeat": a.repeat, "merged": merge, "budget_clock": a.budget_clock}
    p1 = C.write_results(NAME, doc, a.quick, cfg, sess["machine_start"])
    p2 = C.write_results(C.TRACES_NAME, tr, a.quick, tr["config"], sess["machine_start"])
    figs = [] if a.no_plot else plot(doc, tr, a.quick)
    print(f"wrote {p1}, {p2}" + "".join(f", {f}" for f in figs) + f" ({time.time() - t0:.0f} s)")
    return doc


if __name__ == "__main__":
    main()
