"""Shared experiment infrastructure: provenance, champions, engine factory,
trace-driven latency, held-out seeds and results I/O.

Results files
-------------
``write_results(name, payload, quick)`` writes ``results/<name>.json`` (or
``results/quick/<name>.json``) as strict JSON::

    {"experiment": name, "quick": bool, "machine": machine_info() at write time,
     "machine_start": machine_info() at start (if given), "config": {...}, **payload}

Trace-driven latency
--------------------
The machine is shared and heavily loaded, so wall-clock latency measured now
is inflated. E1 measures each engine's decide-latency distribution once and
saves it to ``results/latency_traces.json`` in the format::

    {"traces": {"tetris": {"<engine name>": [ms, ...]}, "backgammon": {...}}, ...}

:class:`TraceLatency` replays such a trace: each ``decide`` draws one latency
(seeded) and reports it as ``meta["sim_latency_ms"]``, which the game
harnesses (``tetris.play_episode``, ``backgammon.play_game``) charge instead of
the measured wall time. ``--live`` mode simply uses the bare engine.

Skip optimisation (does not change results). If the sampled latency exceeds
``skip_if_over(state)`` the engine is not called at all and a neutral
placeholder answer is returned with ``meta["skipped_call"] = True``:

- Tetris (``tetris_lock_bound`` = ``time_to_lock_ms`` in real-time mode): if
  latency > time to lock, ``TetrisSession.step`` locks the piece where it rests
  ("locked_before_answer") before looking at the answer, so its content is
  irrelevant.
- Backgammon (``bg_clock_bound`` = ``move_time_ms``): if latency > the move
  clock, ``BackgammonSession.step`` plays the deterministic fallback (first
  option) whatever the answer.

A margin ``SKIP_EPS_MS`` keeps the skip strictly inside the session's own
condition despite float rounding. The game trajectory is therefore identical
with and without skipping, provided the wrapped engine's later answers do not
depend on mutable state advanced by ``decide`` (true for all engines here
except ``RandomEngine``'s RNG, which :func:`traced_engine` never skips).
Analyses of answer *content* (probabilities, calibration) must exclude
decisions with ``meta["skipped_call"]``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.metadata as _md
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..engines.random_engine import neutral_answer
from ..jev import DecisionEngine, DecisionResult, Question
from ..rsl.store import RunStore, write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
RESULTS, RUNS, FIGURES = ROOT / "results", ROOT / "runs", ROOT / "figures"
TRACES_NAME = "latency_traces"
GAMES = ("tetris", "backgammon")

# Preferred RSL runs for 'jev' (first with a champion wins).
DEFAULT_RUNS: dict[str, tuple[str, ...]] = {"tetris": ("main-deep", "main-search2"),
                                            "backgammon": ("main2", "main")}
DEEP_WIDE_BEAMS = (16, 12)       # ~300 ms median CPU time per decision on the M4 (vs ~75 ms for (8, 6))
SKIP_EPS_MS = 1e-6

# ------------------------------------------------------------------ seeds
# RSL seed ranges (rsl/loop.py, tetris_rsl.py): held-out bench 0..n-1, labelled
# held-out set 900_000+, gate 10^6 + 10^4 g (+i < 10^4), training [10^9, 2^31).
# Experiment seeds below are disjoint from all of them (gate gens < 600).
EVAL_BASE = {"tetris": 7_000_000, "backgammon": 7_500_000}
LATENCY_BASE = {"tetris": 8_000_000, "backgammon": 8_500_000}
_BLOCK = 500_000


def eval_seeds(game: str, n: int, offset: int = 0) -> list[int]:
    """Held-out evaluation seeds for experiments (same list for every engine)."""
    if offset + n > _BLOCK:
        raise ValueError(f"at most {_BLOCK} eval seeds")
    return [EVAL_BASE[game] + offset + i for i in range(n)]


def latency_seeds(game: str, n: int) -> list[int]:
    """Seeds for the states used to measure latency traces (E1)."""
    if n > _BLOCK:
        raise ValueError(f"at most {_BLOCK} latency seeds")
    return [LATENCY_BASE[game] + i for i in range(n)]


# ------------------------------------------------------------- provenance

def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _version(pkg: str) -> str | None:
    try:
        return _md.version(pkg)
    except _md.PackageNotFoundError:
        return None


_STATIC: dict[str, Any] | None = None


def machine_info() -> dict[str, Any]:
    """Platform, CPU, memory, library versions (cached) + load average and timestamp (fresh)."""
    global _STATIC
    if _STATIC is None:
        mem = _sysctl("hw.memsize")
        _STATIC = {
            "platform": platform.platform(), "machine": platform.machine(),
            "cpu_brand": _sysctl("machdep.cpu.brand_string") or platform.processor(),
            "cores": os.cpu_count(),
            "perf_cores": _sysctl("hw.perflevel0.physicalcpu"),
            "eff_cores": _sysctl("hw.perflevel1.physicalcpu"),
            "memory_gb": round(int(mem) / 2 ** 30, 1) if mem and mem.isdigit() else None,
            "python": sys.version.split()[0],
            "versions": {p: _version(p) for p in ("numpy", "torch", "mlx", "mlx-lm", "matplotlib")},
        }
    return {**_STATIC, "loadavg": list(os.getloadavg()), "timestamp": _now(), "unix_time": time.time()}


# --------------------------------------------------------------- champions

@dataclass(frozen=True)
class ModelRef:
    """A loaded Jev generation and where it came from."""
    game: str
    run_id: str
    gen: int
    sha256: str
    path: str
    model: Any
    is_champion: bool

    def info(self) -> dict[str, Any]:
        return {"game": self.game, "run": self.run_id, "gen": self.gen, "sha256": self.sha256,
                "path": self.path, "is_champion": self.is_champion}


def _registry(game: str, run_id: str, root: Path = RUNS) -> dict | None:
    p = Path(root) / game / run_id / "registry.json"
    return json.loads(p.read_text()) if p.exists() else None


def latest_runs(game: str | None = None, root: Path | str = RUNS) -> dict[str, list[dict]]:
    """``{game: [{run, champion, n_gens, last_gen, updated}, ...]}``, most recently updated first.

    Read-only (never creates run directories)."""
    out: dict[str, list[dict]] = {}
    for g in ((game,) if game else GAMES):
        rows = []
        for reg in sorted((Path(root) / g).glob("*/registry.json")):
            d = json.loads(reg.read_text())
            gens = d.get("generations", [])
            rows.append({"run": reg.parent.name, "champion": d.get("champion"), "n_gens": len(gens),
                         "last_gen": gens[-1]["gen"] if gens else None, "updated": reg.stat().st_mtime})
        out[g] = sorted(rows, key=lambda r: -r["updated"])
    return out


def resolve_run(game: str, run_id: str | None = None, root: Path | str = RUNS) -> str:
    """Explicit run, else the first DEFAULT_RUNS entry with a champion, else (with a
    warning) the most recently updated run that has one."""
    if run_id is not None:
        return run_id
    for r in DEFAULT_RUNS[game]:
        reg = _registry(game, r, Path(root))
        if reg and reg.get("champion") is not None:
            return r
    for row in latest_runs(game, root)[game]:
        if row["champion"] is not None:
            warnings.warn(f"no champion in {DEFAULT_RUNS[game]}; falling back to run {row['run']!r}")
            return row["run"]
    raise LookupError(f"no {game} run with a champion under {root}")


def _plugin(game: str) -> Any:
    if game == "tetris":
        from ..rsl.tetris_rsl import TetrisRSLPlugin
        return TetrisRSLPlugin(log=lambda *_: None)
    from ..rsl.backgammon_rsl import BackgammonRSLPlugin
    return BackgammonRSLPlugin(log=lambda *_: None)


def load_jev(game: str, run_id: str | None = None, gen: int | None = None,
             root: Path | str = RUNS) -> ModelRef:
    """Load generation ``gen`` (default: the champion *now*) of a run via RunStore +
    the plugin's ``load_payload``; sha256 is of the exact bytes loaded."""
    import torch
    run_id = resolve_run(game, run_id, root)
    if _registry(game, run_id, Path(root)) is None:
        raise LookupError(f"run {game}/{run_id} does not exist under {root}")
    store = RunStore(root, game, run_id)
    champ = store.registry["champion"]
    g = champ if gen is None else gen
    if g is None:
        raise LookupError(f"run {game}/{run_id} has no champion yet")
    entry = next((e for e in store.registry["generations"] if e["gen"] == g), None)
    if entry is None:
        raise LookupError(f"generation {g} not in {game}/{run_id}")
    path = store.dir / entry["model_path"]
    raw = path.read_bytes()
    import hashlib
    sha = hashlib.sha256(raw).hexdigest()
    payload = torch.load(BytesIO(raw), map_location="cpu", weights_only=False)
    model = _plugin(game).load_payload(payload)
    return ModelRef(game, run_id, int(g), sha, str(path.relative_to(ROOT) if path.is_relative_to(ROOT)
                                                    else path), model, g == champ)


def champion(game: str, run_id: str | None = None, root: Path | str = RUNS) -> tuple[int, Any, str]:
    """(gen, model, sha256) of the current champion (model = plugin.load_payload(payload))."""
    ref = load_jev(game, run_id, None, root)
    return ref.gen, ref.model, ref.sha256


# ----------------------------------------------------------- engine factory

TETRIS_ENGINES = ("random", "el-tetris", "search2", "deep", "deep-wide", "jev", "jev-gen<k>",
                  "llm-1.5b", "llm-7b", "llm-1.5b-json", "llm-7b-json", "router:<s2>:<tau>")
BG_ENGINES = ("random", "heuristic", "search2", "jev", "jev-gen<k>", "jev-2ply",
              "llm-1.5b", "llm-7b", "llm-1.5b-json", "llm-7b-json", "router:<s2>:<tau>")
_LLM = re.compile(r"llm-(1\.5b|7b)(-json)?$")
_GEN = re.compile(r"jev-gen(\d+)$")


def parse_router(name: str) -> tuple[str, float]:
    """'router:<s2>:<tau>' -> (s2, tau)."""
    _, s2, tau = name.split(":")
    return s2, float(tau)


def _llm(name: str, seed: int, **kw: Any) -> Any:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from ..engines.llm_mlx import QWEN_1_5B, QWEN_7B, MLXLLMEngine
    size, js = _LLM.match(name).groups()
    mid = QWEN_1_5B if size == "1.5b" else QWEN_7B
    eng = MLXLLMEngine(mid, style="json" if js else "index", name=name, seed=seed, **kw)
    eng.provenance = {"engine": name, "model_id": mid, "style": eng.style}
    return eng


def make_engine(game: str, name: str, *, run: str | None = None, seed: int = 0,
                traces: Mapping[str, Sequence[float]] | None = None, trace_seed: int = 0,
                **kw: Any) -> DecisionEngine:
    """Build an engine by name (see TETRIS_ENGINES / BG_ENGINES); ``engine.name == name``.

    ``engine.provenance`` (see :func:`engine_info`) records run / gen / sha256 /
    model id. ``run`` overrides the RSL run for jev*; ``kw`` go to the constructor
    (router: ``safety_ms``, ``s2_latency``). If ``traces`` (engine name -> ms list)
    is given, a router's sub-engines are trace-wrapped (see :func:`traced_engine`);
    other engines are returned bare (use traced_engine for those).
    """
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}")
    prov: dict[str, Any] = {"engine": name, "game": game}
    if name.startswith("router:"):
        from ..rsl.router import RouterEngine, backgammon_deadline, tetris_deadline
        s2, tau = parse_router(name)
        if traces is not None:
            s1e = traced_engine(game, "jev", traces, seed=trace_seed, run=run, skip=False)
            s2e = traced_engine(game, s2, traces, seed=trace_seed + 1, run=run)
        else:
            s1e, s2e = make_engine(game, "jev", run=run, seed=seed), make_engine(game, s2, run=run, seed=seed)
        dl = tetris_deadline if game == "tetris" else backgammon_deadline
        eng = RouterEngine(s1e, s2e, tau, dl, name=name, **kw)
        eng.provenance = {**prov, "tau": tau, "s1": engine_info(s1e), "s2": engine_info(s2e),
                          "traced": traces is not None}
        return eng
    if _LLM.match(name):
        eng = _llm(name, seed, **kw)
        eng.provenance["game"] = game
        return eng
    if name == "random":
        from ..engines.random_engine import RandomEngine
        eng = RandomEngine(seed=seed, name=name)
    elif name in ("jev", "jev-2ply") or _GEN.match(name):
        m = _GEN.match(name)
        ref = load_jev(game, run, int(m.group(1)) if m else None)
        prov |= ref.info()
        if game == "tetris":
            if name == "jev-2ply":
                raise ValueError("jev-2ply is a backgammon engine")
            from ..engines.jev_tetris import JevTetris
            eng = JevTetris(ref.model, seed=seed, name=name, **kw)
        elif name == "jev-2ply":
            from ..engines.jev_backgammon import jev_search
            eng = jev_search(ref.model, name=name, **kw)
        else:
            from ..engines.jev_backgammon import JevBackgammon
            eng = JevBackgammon(ref.model, seed=seed, name=name, **kw)
    elif game == "tetris":
        if name == "el-tetris":
            from ..engines.heuristic_tetris import TetrisElTetris
            eng = TetrisElTetris(name=name, **kw)
        elif name == "search2":
            from ..engines.search_tetris import TetrisSearch
            eng = TetrisSearch(name=name, **kw)
        elif name in ("deep", "deep-wide"):
            from ..engines.search_tetris_deep import TetrisDeepSearch
            b = DEEP_WIDE_BEAMS if name == "deep-wide" else (8, 6)
            kw = {"beam1": b[0], "beam2": b[1], **kw}
            eng = TetrisDeepSearch(name=name, **kw)
            prov |= {"beam1": eng.beam1, "beam2": eng.beam2}
        else:
            raise ValueError(f"unknown tetris engine {name!r}; known: {TETRIS_ENGINES}")
    else:
        if name == "heuristic":
            from ..engines.heuristic_backgammon import BackgammonHeuristic
            eng = BackgammonHeuristic(name=name, **kw)
        elif name == "search2":
            from ..engines.search_backgammon import BackgammonSearch
            eng = BackgammonSearch(name=name, **kw)
        else:
            raise ValueError(f"unknown backgammon engine {name!r}; known: {BG_ENGINES}")
    eng.provenance = prov
    return eng


def engine_info(engine: Any) -> dict[str, Any]:
    """Provenance dict of an engine built by make_engine / traced_engine."""
    info = dict(getattr(engine, "provenance", None) or {"engine": getattr(engine, "name", type(engine).__name__)})
    if isinstance(engine, TraceLatency):
        info = {**engine_info(engine.engine), **info}
    return info


# --------------------------------------------------------- trace latency

def tetris_lock_bound(state: Mapping[str, Any]) -> float | None:
    """Latency above which the Tetris piece locks before any answer (real-time only)."""
    return float(state["time_to_lock_ms"]) if state.get("realtime") else None


def bg_clock_bound(state: Mapping[str, Any]) -> float | None:
    """Latency above which Backgammon plays the clock fallback (None = no clock)."""
    mt = state.get("move_time_ms")
    return None if mt is None else float(mt)


BOUNDS: dict[str, Callable[[Mapping[str, Any]], float | None]] = {
    "tetris": tetris_lock_bound, "backgammon": bg_clock_bound}


class TraceLatency:
    """Engine wrapper that reports a latency sampled (seeded, with replacement) from
    an empirical trace as ``meta['sim_latency_ms']``; see the module docstring for
    the skip optimisation. Counters: ``n_calls``, ``n_skipped``."""

    def __init__(self, engine: DecisionEngine, samples_ms: Sequence[float], seed: int = 0,
                 skip_if_over: Callable[[Mapping[str, Any]], float | None] | None = None,
                 name: str | None = None):
        if len(samples_ms) == 0:
            raise ValueError("empty latency trace")
        self.engine, self.samples = engine, [float(x) for x in samples_ms]
        self.rng, self.seed = random.Random(seed), seed
        self.skip_if_over = skip_if_over
        self.name = name or engine.name
        self.provenance = {"trace_n": len(self.samples), "trace_median_ms": float(np.median(self.samples)),
                           "trace_seed": seed, "skip": skip_if_over is not None}
        self.n_calls = self.n_skipped = 0

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        lat = self.samples[self.rng.randrange(len(self.samples))]
        self.n_calls += 1
        bound = self.skip_if_over(state) if self.skip_if_over is not None else None
        if bound is not None and lat > bound + SKIP_EPS_MS:
            self.n_skipped += 1
            answers = {k: neutral_answer(q, state) for k, q in questions.items()}
            return DecisionResult(answers, self.name, 0.0,
                                  {"sim_latency_ms": lat, "skipped_call": True,
                                   "native": {k: False for k in questions}})
        res = self.engine.decide(state, questions)
        meta = {**(res.meta or {}), "sim_latency_ms": lat, "wall_ms": res.latency_ms, "skipped_call": False}
        return DecisionResult(res.answers, self.name, res.latency_ms, meta)


def traces_path(quick: bool = False) -> Path:
    return (RESULTS / "quick" if quick else RESULTS) / f"{TRACES_NAME}.json"


def load_traces(path: Path | str | None = None) -> tuple[dict[str, dict[str, list[float]]], str]:
    """(traces[game][engine] -> ms list, source path). Default: the full E1 file, else the quick one."""
    cands = [Path(path)] if path is not None else [traces_path(False), traces_path(True)]
    for p in cands:
        if p.exists():
            d = json.loads(p.read_text())
            return d.get("traces", d), str(p)
    raise FileNotFoundError(f"no latency traces at {[str(c) for c in cands]}; run E1 first "
                            "(python -m jev_arena.experiments.e1_latency) or use --live")


def traced_engine(game: str, name: str, traces: Mapping[str, Sequence[float]], seed: int = 0,
                  skip: bool = True, **kw: Any) -> DecisionEngine:
    """make_engine(game, name) wrapped in TraceLatency with ``traces[name]``; routers
    get trace-wrapped sub-engines instead (S2 may be skipped, S1 never). ``skip``
    enables the lock/clock skip (never for 'random', whose RNG would diverge)."""
    if name.startswith("router:"):
        return make_engine(game, name, traces=traces, trace_seed=seed, **kw)
    if name not in traces:
        raise KeyError(f"no {game} latency trace for {name!r} (have {sorted(traces)})")
    eng = make_engine(game, name, seed=seed, **kw)
    use_skip = skip and name != "random"
    return TraceLatency(eng, traces[name], seed=seed, skip_if_over=BOUNDS[game] if use_skip else None)


# ------------------------------------------------------------- utilities

def timed_decide(engine: DecisionEngine, state: dict, questions: Mapping[str, Question]
                 ) -> tuple[DecisionResult, float, float]:
    """(result, wall_ms, cpu_ms). CPU time of this process is far less sensitive to
    machine load than wall time (it excludes time spent waiting for a core)."""
    w, c = time.perf_counter(), time.process_time()
    res = engine.decide(state, questions)
    return res, (time.perf_counter() - w) * 1000.0, (time.process_time() - c) * 1000.0


def lat_summary(xs: Sequence[float]) -> dict[str, float | int | None]:
    """n, mean, median, p10, p90, p99, max (ms); None entries for an empty list."""
    a = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    if a.size == 0:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None, "p99": None, "max": None}
    q = np.percentile(a, [10, 50, 90, 99])
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(q[1]), "p10": float(q[0]),
            "p90": float(q[2]), "p99": float(q[3]), "max": float(a.max())}


def mean_ci(xs: Sequence[float], z: float = 1.96) -> tuple[float, float, float]:
    """(mean, lo, hi) normal-approximation CI of the mean."""
    a = np.asarray(xs, float)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(a.mean())
    h = z * float(a.std(ddof=1)) / np.sqrt(a.size) if a.size > 1 else 0.0
    return m, m - h, m + h


# ---------------------------------------------------------------- results

def results_path(name: str, quick: bool = False) -> Path:
    return (RESULTS / "quick" if quick else RESULTS) / f"{name}.json"


def write_results(name: str, payload: Mapping[str, Any], quick: bool,
                  config: Mapping[str, Any] | None = None,
                  machine_start: Mapping[str, Any] | None = None) -> Path:
    """Write strict JSON results (non-finite floats -> null) with provenance; returns the path."""
    doc: dict[str, Any] = {"experiment": name, "quick": bool(quick), "machine": machine_info()}
    if machine_start is not None:
        doc["machine_start"] = dict(machine_start)
    doc["config"] = dict(config or payload.get("config", {}))
    doc.update({k: v for k, v in payload.items() if k != "config"})
    path = results_path(name, quick)
    write_json_atomic(path, doc)
    return path


def load_results(name: str, quick: bool = False) -> dict[str, Any]:
    return json.loads(results_path(name, quick).read_text())


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """--quick, --live, --seed, --traces, --run-tetris, --run-backgammon."""
    ap.add_argument("--quick", action="store_true", help="small run (< 10 min) -> results/quick/")
    ap.add_argument("--live", action="store_true", help="use real measured latency instead of E1 traces")
    ap.add_argument("--seed", type=int, default=0, help="engine / trace sampling seed")
    ap.add_argument("--traces", default=None, help="latency trace file (default: results/latency_traces.json)")
    ap.add_argument("--run-tetris", default=None, help="RSL run id for tetris jev (default: auto)")
    ap.add_argument("--run-backgammon", default=None, help="RSL run id for backgammon jev (default: auto)")
    return ap


