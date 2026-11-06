"""E2 -- real-time Tetris: lines cleared vs fixed gravity level, per engine.

Usage::

    python -m jev_arena.experiments.e2_realtime [--quick] [--live] [--tau T|auto] [--no-garbage]
        [--no-sweep] [--engines a,b,...] [--trace-kind traces|traces_wall|traces_cpu] [--plot-only]
        [--jev-gen K] [--jev-sha SHA]

Three parts, all on the same held-out seeds (``common.eval_seeds``):

1. ``levels``: clean-board real-time sessions (``TetrisSession(realtime=True)``),
   fixed level in LEVELS, for every engine in ENGINES.
2. ``garbage``: the same on the GarbageBench board (6 garbage rows + one rising
   row every 3 pieces, ``GarbageSession(realtime=True)``) for a subset. With
   ``--tau auto`` its router uses E5's GarbageBench optimum (``e5_router --board
   garbage``) if one exists for this S2 / Jev, else the clean tau*.
3. ``sweep``: Deep search behind a *fixed* synthetic latency L (no trace) at
   SWEEP_LEVELS -> lines(L, level). Same decision quality everywhere, so this
   isolates the pure latency effect.

Latency (``--live`` off, default): each decision is charged a latency sampled
from the engine's E1 trace (``results/latency_traces.json``) with *common random
numbers*: the draw for piece i is seeded by (leaf engine, game seed, --seed, i)
only (:class:`CRNLatency`), so arms that differ in tau / level see the same
latency for the same piece, and a router's S2 draw does not shift with the
number of earlier escalations. Engines
missing from it are measured on the fly (``ensure_traces``: CPU time for numpy
engines, wall time for MLX LLMs; saved to ``results[/quick]/fallback_latency_traces.json``)
with a warning. ``--trace-kind traces_wall`` replays E1's loaded-machine wall
times instead (results / figures get a ``_wall`` suffix). ``--live`` charges the
real measured wall time of each call. Caveat: E1's default pick is CPU time for
numpy engines but *loaded-machine wall time* for the MLX LLMs (GPU work has no
CPU clock); LLM rows are labelled so in figures and ``config.latency.clock``.

Jev pinning: the champion is resolved once at start (or ``--jev-gen K``), loaded
as ``jev-gen<K>`` and checked against ``--jev-sha`` if given; ``jev_pin`` in the
results records gen / sha256 and whether the registry champion moved during the
run. Re-run with ``--jev-gen`` to reproduce a stored file.

Statistics: 95% CIs use Student-t quantiles (none at n=1); tau comparisons are
paired over seeds (:func:`paired_diff`).

Exact optimisations (results identical with and without them):

* *Skip* (``common.TraceLatency``): if the sampled latency exceeds the time to
  lock, the piece locks before any answer is read, so the engine is not called.
* *Decision cache* (:class:`DecisionCache`, trace mode only, deterministic
  search engines only): their answer is a pure function of (board, current,
  preview, 7-bag remainder), so a repeated state reuses the stored answer.
  Identical seeds give identical states across levels / latencies until the
  trajectories diverge, which makes this hit often. The charged latency is
  still the trace sample, so the cache changes CPU cost only.

Expected time on the loaded M4 (load ~100): quick ~8-10 min; full ~10-16 h
(dominated by deep-wide / router at low levels and the LLMs at levels 0-5).
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import common as C
from ..engines.search_tetris_deep import bag_remaining
from ..games.tetris import TetrisSession, tetris_questions
from ..jev import DecisionResult, Question

LEVELS = (0, 5, 9, 13, 16, 19, 29)
ENGINES = ("random", "el-tetris", "search2", "deep", "deep-wide", "jev", "router:deep-wide:{tau}",
           "llm-1.5b", "llm-7b")
GARBAGE_ENGINES = ("el-tetris", "search2", "deep", "jev", "router:deep-wide:{tau}")
SWEEP_LAT_MS = (1, 10, 50, 100, 200, 400, 800, 1600)
SWEEP_LEVELS = (0, 9, 19, 29)
CACHEABLE = frozenset({"search2", "deep", "deep-wide"})     # deterministic, state-pure engines
LLM_PREFIX = "llm-"
# two-sided 95% Student-t quantiles t_{0.975, df}, df = 1..30 (no scipy in the venv)
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
         2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
         2.052, 2.048, 2.045, 2.042)
DEFAULT_TAU = 0.8
REASONS = ("executed", "path_diverted", "path_blocked", "locked_during_input",
           "locked_before_answer", "deadline_missed", "invalid_option")

# (seeds, max_pieces) per mode and engine class
PLAN = {"full": {"fast": (8, 300), "llm": (3, 150), "garbage": (8, 300), "sweep": (4, 300)},
        "quick": {"fast": (1, 100), "llm": (1, 6), "garbage": (1, 60), "sweep": (1, 40)}}
QUICK_LEVELS = {"llm": (0, 9, 19, 29), "garbage": (0, 19), "sweep": SWEEP_LEVELS}
QUICK_SLOW_PIECES = 40          # deep-wide and router in quick mode (~2 s wall per call when loaded)


# ------------------------------------------------------------ engine wrappers

class DecisionCache:
    """Exact memo for engines whose answer depends only on (rows, current, preview,
    bag remainder) and the question keys (here: search2, deep, deep-wide)."""

    def __init__(self, engine: Any, max_size: int = 200_000):
        self.engine, self.name, self.max_size = engine, engine.name, max_size
        self.provenance = {**getattr(engine, "provenance", {}), "decision_cache": True}
        self.store: dict[tuple, DecisionResult] = {}
        self.hits = self.misses = 0

    @staticmethod
    def key(state: Mapping[str, Any], questions: Mapping[str, Question]) -> tuple:
        sess = state.get("_session")
        bag = bag_remaining(sess.history, state["preview"]) if sess is not None else state.get("bag_remaining")
        return (tuple(state["rows"]), state["current"], state["preview"], bag, tuple(sorted(questions)))

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        k = self.key(state, questions)
        hit = self.store.get(k)
        if hit is not None:
            self.hits += 1
            return DecisionResult(hit.answers, hit.engine, hit.latency_ms, {**hit.meta, "cache_hit": True})
        self.misses += 1
        res = self.engine.decide(state, questions)
        if len(self.store) < self.max_size:
            self.store[k] = res
        return res


def trace_seed(*parts: Any) -> int:
    """Stable 32-bit seed from parts."""
    return zlib.crc32("|".join(map(str, parts)).encode())


# ------------------------------------------------------------- statistics

def t975(n: int) -> float | None:
    """t_{0.975, n-1} (None for n < 2; normal 1.96 beyond df 30)."""
    return None if n < 2 else (_T975[n - 2] if n - 1 <= len(_T975) else 1.96)


def t_ci(xs: Sequence[float]) -> tuple[float, float | None, float | None]:
    """(mean, lo, hi) Student-t 95% CI of the mean; lo = hi = None when n < 2."""
    a = np.asarray(xs, float)
    if a.size == 0:
        return float("nan"), None, None
    m = float(a.mean())
    if a.size < 2:
        return m, None, None
    h = t975(a.size) * float(a.std(ddof=1)) / math.sqrt(a.size)
    return m, m - h, m + h


def paired_diff(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, Any]:
    """Paired a - b over the seeds both have: n, mean, t-CI, per-seed diffs and
    ``significant`` (t-CI excludes 0; if all diffs are equal, a two-sided sign test
    at 5%; always False for n < 2)."""
    ks = sorted(set(a) & set(b))
    d = [float(a[k]) - float(b[k]) for k in ks]
    m, lo, hi = t_ci(d) if d else (float("nan"), None, None)
    if len(d) >= 2 and lo == hi:                 # zero variance: t undefined -> exact sign test
        sig = m != 0.0 and 2 * 0.5 ** len(d) < 0.05          # needs n >= 6 identical non-zero diffs
    else:
        sig = lo is not None and (lo > 0 or hi < 0)
    return {"n": len(d), "mean": m, "lo": lo, "hi": hi, "diffs": dict(zip(ks, d)), "significant": bool(sig)}


class CRNLatency(C.TraceLatency):
    """TraceLatency with common random numbers: the sample for a decision is drawn
    from ``Random(crc32(key|piece index))`` (key = leaf engine, game seed, base seed),
    i.e. it depends on *which piece* it is, not on how many calls came before. Same
    skip rule as TraceLatency (the skip just avoids computing a discarded answer)."""

    def __init__(self, engine: Any, samples_ms: Sequence[float], key: str, **kw: Any):
        super().__init__(engine, samples_ms, seed=trace_seed(key), **kw)
        self.key = key
        self.provenance |= {"crn_key": key}

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        self.rng.seed(trace_seed(self.key, state["pieces"]))
        return super().decide(state, questions)


# --------------------------------------------------------------- Jev pinning

def pin_jev(run: str | None = None, gen: int | None = None) -> int:
    """Generation to use for 'jev' for the whole run: ``gen`` or the champion now."""
    if gen is not None:
        return int(gen)
    rid = C.resolve_run("tetris", run)
    champ = C._registry("tetris", rid)["champion"]
    if champ is None:
        raise LookupError(f"tetris/{rid} has no champion yet")
    return int(champ)


def add_jev_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--jev-gen", type=int, default=None,
                    help="pin Jev to this generation (default: the champion at start of run)")
    ap.add_argument("--jev-sha", default=None, help="assert the loaded Jev's sha256 (prefix ok)")
    return ap


class EngineBank:
    """Loads each base engine once (Jev champion pinned at first use) and builds
    per-episode wrappers: trace latency (+skip), fixed latency, routers."""

    def __init__(self, traces: Mapping[str, Sequence[float]] | None, run: str | None = None,
                 cache: bool = True, jev_gen: int | None = None, jev_sha: str | None = None):
        self.traces, self.run = traces, run
        self.live = traces is None
        self.cache = cache and not self.live
        self.jev_gen, self.jev_sha = jev_gen, jev_sha
        self._base: dict[str, Any] = {}

    def base(self, name: str) -> Any:
        if name not in self._base:
            spec = f"jev-gen{self.jev_gen}" if name == "jev" and self.jev_gen is not None else name
            e = C.make_engine("tetris", spec, run=self.run)
            if name == "jev":
                sha = e.provenance.get("sha256", "")
                if self.jev_sha and not sha.startswith(self.jev_sha):
                    raise RuntimeError(f"Jev sha256 {sha[:12]} != --jev-sha {self.jev_sha}")
            self._base[name] = DecisionCache(e) if self.cache and name in CACHEABLE else e
        return self._base[name]

    def leaf(self, name: str, game_seed: int, base_seed: int = 0, skip: bool = True) -> Any:
        key = f"{name}|{game_seed}|{base_seed}"
        e = C.make_engine("tetris", "random", seed=trace_seed(key)) if name == "random" else self.base(name)
        if self.live:
            return e
        return CRNLatency(e, self.traces[name], key,
                          skip_if_over=C.tetris_lock_bound if skip and name != "random" else None)

    def fixed(self, name: str, ms: float, seed: int = 0) -> C.TraceLatency:
        """``name`` behind a constant simulated latency (skip on lock; valid in live mode too)."""
        return C.TraceLatency(self.base(name), [float(ms)], seed=seed, skip_if_over=C.tetris_lock_bound,
                              name=f"{name}@{ms:g}ms")

    def build(self, name: str, game_seed: int, base_seed: int = 0) -> Any:
        """Per-episode engine. Latency streams depend on (leaf, game seed, base seed,
        piece) only -- never on tau or level -- so arms are compared with common random numbers."""
        if not name.startswith("router:"):
            return self.leaf(name, game_seed, base_seed)
        from ..rsl.router import RouterEngine, tetris_deadline
        s2, tau = C.parse_router(name)
        return RouterEngine(self.leaf("jev", game_seed, base_seed, skip=False),
                            self.leaf(s2, game_seed, base_seed), tau, tetris_deadline, name=name)

    def jev_pin(self) -> dict[str, Any]:
        """gen / sha256 of the Jev actually used, and the registry champion now."""
        info = C.engine_info(self.base("jev"))
        now = pin_jev(self.run)
        return {"gen": info.get("gen"), "sha256": info.get("sha256"), "run": info.get("run"),
                "pinned_by": "cli" if self.jev_sha or self.jev_gen is not None else "champion_at_start",
                "champion_at_end": now, "champion_changed": now != info.get("gen")}

    def info(self, name: str) -> dict[str, Any]:
        if name.startswith("router:"):
            s2, tau = C.parse_router(name)
            return {"engine": name, "tau": tau, "s1": self.info("jev"), "s2": self.info(s2)}
        d = C.engine_info(self.base(name)) if name != "random" else {"engine": "random", "game": "tetris"}
        if not self.live:
            d["trace"] = C.lat_summary(self.traces[name])
        return d

    def leaves(self, names: Iterable[str]) -> list[str]:
        out: list[str] = []
        for n in names:
            for x in ((["jev", C.parse_router(n)[0]]) if n.startswith("router:") else [n]):
                if x not in out:
                    out.append(x)
        return out

    def cache_stats(self) -> dict[str, dict[str, int]]:
        return {n: {"hits": e.hits, "misses": e.misses, "size": len(e.store)}
                for n, e in self._base.items() if isinstance(e, DecisionCache)}


# ----------------------------------------------------------------- traces

def _measure_states(n: int) -> list[tuple[dict, dict]]:
    """Mid-game states (El-Tetris, turn-based, latency seeds), every 7th piece."""
    el = C.make_engine("tetris", "el-tetris")
    out: list[tuple[dict, dict]] = []
    for seed in C.latency_seeds("tetris", 50):
        s = TetrisSession(seed, realtime=False, max_pieces=7 * n + 3)
        while not s.done and len(out) < n:
            st = s.observation()
            qs = tetris_questions(st, ("action",))
            st["_session"] = s
            if s.pieces % 7 == 3:
                out.append((st, qs))
            s.step(el.decide(st, qs).choice("action"), 0.0)
        if len(out) >= n:
            break
    return out


def measure_trace(name: str, n: int, run: str | None = None) -> dict[str, Any]:
    """Small on-the-fly latency trace: one untimed warm-up, then n decisions.
    CPU time for numpy engines (robust to machine load), wall time for MLX LLMs (GPU)."""
    eng = C.make_engine("tetris", name, run=run)
    states = _measure_states(n + 1)
    eng.decide(*states[0])
    wall, cpu = [], []
    for st, qs in states[1:]:
        _, w, c = C.timed_decide(eng, st, qs)
        wall.append(w)
        cpu.append(c)
    clock = "wall" if name.startswith(LLM_PREFIX) else "cpu"
    return {"samples_ms": wall if clock == "wall" else cpu, "clock": clock, "wall_ms": wall, "cpu_ms": cpu,
            "loadavg": list(__import__("os").getloadavg()), "info": C.engine_info(eng)}


TRACE_KINDS = ("traces", "traces_wall", "traces_cpu")   # E1 keys: default pick / loaded wall / CPU time


def suffix(kind: str) -> str:
    """Results / figure name suffix for a trace kind ('' for the default)."""
    return "" if kind in ("traces", "live") else "_" + kind.split("_", 1)[1]


def ensure_traces(names: Sequence[str], quick: bool, path: str | None = None,
                  run: str | None = None, kind: str = "traces"
                  ) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Tetris traces for ``names`` (leaf engines) from the E1 file (``kind`` = its key:
    'traces' = E1's per-engine pick, 'traces_wall' = loaded-machine wall time,
    'traces_cpu' = CPU time); missing engines are measured on the fly (with a warning)
    and cached in results[/quick]/fallback_latency_traces.json."""
    if kind not in TRACE_KINDS:
        raise ValueError(f"trace kind must be one of {TRACE_KINDS}")
    cands = [Path(path)] if path is not None else [C.traces_path(False), C.traces_path(True)]
    src = next((str(p) for p in cands if p.exists()), None)
    d = json.loads(open(src).read()) if src else {}
    tt = dict(((d.get(kind) if kind != "traces" else d.get("traces", d)) or {}).get("tetris", {}))
    e1_src = d.get("sources", {})
    missing = [n for n in names if n not in tt]
    kind_metric = {"traces_wall": "wall", "traces_cpu": "cpu"}.get(kind)
    meta: dict[str, Any] = {"source": src, "kind": kind, "from_e1": sorted(n for n in names if n in tt), "fallback": {},
                            "e1_sources": {}, "clock": {}}
    for n in meta["from_e1"]:                    # provenance of the trace actually replayed
        es = dict(e1_src.get(f"tetris:{n}") or {})
        if kind_metric is not None:
            es = {**es, "metric": kind_metric, "n": len(tt[n]), "median_ms": float(np.median(tt[n])),
                  "note": f"E1 '{kind}' key (e1 default pick metric was {es.get('metric')})"}
        meta["e1_sources"][n] = es
        meta["clock"][n] = es.get("metric")
    if missing:
        fp = C.results_path("fallback_latency_traces", quick)
        fb = json.loads(fp.read_text()) if fp.exists() else {"tetris": {}}
        for n in missing:
            if n not in fb["tetris"]:
                k = 4 if n.startswith(LLM_PREFIX) else (8 if n in ("deep-wide",) else 16)
                warnings.warn(f"no E1 latency trace for tetris/{n}; measuring {k} decisions on the fly "
                              "(run e1_latency for proper traces)")
                fb["tetris"][n] = measure_trace(n, k, run)
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(json.dumps(fb, indent=1))
            f = fb["tetris"][n]
            tt[n] = f["wall_ms"] if kind == "traces_wall" else f["cpu_ms"] if kind == "traces_cpu" else f["samples_ms"]
            meta["fallback"][n] = {"path": str(fp.relative_to(C.ROOT)), "clock": {"traces_wall": "wall", "traces_cpu": "cpu"}.get(kind, f["clock"]),
                                   "n": len(tt[n]), "loadavg": fb["tetris"][n]["loadavg"],
                                   "median_ms": float(np.median(tt[n]))}
            meta["clock"][n] = meta["fallback"][n]["clock"]
    return {n: tt[n] for n in names}, meta


# ---------------------------------------------------------------- episodes

def make_session(variant: str, seed: int, level: int, max_pieces: int) -> TetrisSession:
    if variant == "clean":
        return TetrisSession(seed, level=level, realtime=True, max_pieces=max_pieces)
    from ..rsl.tetris_rsl import GarbageSession
    return GarbageSession(seed, realtime=True, level=level, max_pieces=max_pieces)


def run_episode(engine: Any, seed: int, level: int, *, variant: str = "clean",
                max_pieces: int = 300) -> dict[str, Any]:
    """One real-time episode (questions: action only). Latency charged = meta['sim_latency_ms']
    if present, else the measured wall time. Router stats are read from its meta."""
    s = make_session(variant, seed, level, max_pieces)
    reasons: Counter = Counter()
    lats: list[float] = []
    conf: list[float] = []
    ckeys: list[int] = []                           # state ids for de-duplicating confidences
    n_skip = n_esc = n_dl = n_s2_late = 0
    t0 = time.perf_counter()
    while not s.done:
        st = s.observation()
        qs = tetris_questions(st, ("action",))
        st["_session"] = s
        w = time.perf_counter()
        res = engine.decide(st, qs)
        wall = (time.perf_counter() - w) * 1000.0
        m = res.meta or {}
        lat = float(m.get("sim_latency_ms", wall))
        info = s.step(res.choice("action"), lat)
        reasons[info.info["reason"]] += 1
        lats.append(lat)
        n_skip += bool(m.get("skipped_call"))
        if "confidence" in m:                       # router
            conf.append(float(m["confidence"]))
            ckeys.append(trace_seed(seed, st["pieces"], tuple(st["rows"]), st["current"], st["preview"]))
            n_esc += bool(m["escalated"])
            n_dl += bool(m["skipped_for_deadline"])
            n_s2_late += bool((m.get("s2_meta") or {}).get("skipped_call"))
    n = max(s.pieces, 1)
    ep = {"seed": seed, "level": level, "variant": variant, "max_pieces": max_pieces,
          "lines": s.lines, "pieces": s.pieces, "points": s.points, "topped_out": s.topped_out,
          "reasons": dict(reasons), "latency": C.lat_summary(lats), "skipped_calls": n_skip,
          "wall_s": time.perf_counter() - t0}
    if conf:
        ep |= {"escalation_rate": n_esc / n, "deadline_skip_rate": n_dl / n, "s2_late_rate": n_s2_late / n,
               "low_conf_rate": float(np.mean(np.asarray(conf) < engine.tau)),
               "conf_hist": np.histogram(conf, bins=50, range=(0.0, 1.0))[0].tolist(),
               "_conf": list(zip(ckeys, conf))}     # in-memory only (see public())
    return ep


def public(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Episode without in-memory-only fields (keys starting with '_') for the results file."""
    return {k: v for k, v in ep.items() if not k.startswith("_")}


def aggregate(eps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean / Student-t 95% CI of lines (None at n=1), per-seed lines, top-out fraction,
    reason fractions, latency."""
    lines = [e["lines"] for e in eps]
    m, lo, hi = t_ci(lines)
    rc: Counter = Counter()
    for e in eps:
        rc.update(e["reasons"])
    tot = sum(rc.values()) or 1
    d = {"n": len(eps), "lines_mean": m, "lines_lo": lo, "lines_hi": hi,
         "lines_median": float(np.median(lines)) if lines else None,
         "per_seed": {str(e["seed"]): e["lines"] for e in eps},
         "pieces_mean": float(np.mean([e["pieces"] for e in eps])),
         "points_mean": float(np.mean([e["points"] for e in eps])),
         "topout_frac": float(np.mean([e["topped_out"] for e in eps])),
         "reasons": {r: rc[r] / tot for r in sorted(rc, key=lambda r: REASONS.index(r) if r in REASONS else 99)},
         "latency_mean_ms": float(np.mean([e["latency"]["mean"] for e in eps])),
         "latency_median_ms": float(np.median([e["latency"]["median"] for e in eps])),
         "skipped_call_frac": sum(e["skipped_calls"] for e in eps) / tot,
         "wall_s": float(sum(e["wall_s"] for e in eps))}
    for k in ("escalation_rate", "deadline_skip_rate", "s2_late_rate", "low_conf_rate"):
        if eps and k in eps[0]:
            d[k] = float(np.mean([e[k] for e in eps]))
    return d


def run_cell(bank: EngineBank, name: str, level: int, seeds: Sequence[int], max_pieces: int,
             variant: str = "clean", base_seed: int = 0) -> list[dict[str, Any]]:
    eps = []
    for sd in seeds:
        eng = bank.build(name, sd, base_seed)
        eps.append({"engine": name, **run_episode(eng, sd, level, variant=variant, max_pieces=max_pieces)})
    return eps


# -------------------------------------------------------------- tau* lookup

def _tau_from_e5(name: str, s2: str, jev_sha: str | None, rejected: list[str], strict: bool
                 ) -> tuple[float, dict[str, Any]] | None:
    """E5 overall optimum from results[/quick]/<name>.json (full first), or None. A full file
    without an optimum (run in progress) raises if ``strict``, else is recorded in ``rejected``
    and the quick file is *not* used either."""
    for quick in (False, True):
        p = C.results_path(name, quick)
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        rel = str(p.relative_to(C.ROOT))
        opts = d.get("optimum")
        if not opts:
            if strict:
                raise RuntimeError(f"{rel} exists but has no optimum (E5 still running?); pass --tau explicitly")
            rejected.append(f"{rel}: no optimum yet (E5 still running?)")
            return None
        e5_sha = ((d.get("engines") or {}).get("jev") or {}).get("sha256")
        if s2 not in opts or not (opts[s2] or {}).get("overall"):
            rejected.append(f"{rel}: no optimum for S2={s2} (has {sorted(opts)})")
        elif jev_sha is not None and e5_sha != jev_sha:
            rejected.append(f"{rel}: Jev sha {str(e5_sha)[:12]} != {jev_sha[:12]}")
        else:
            o = opts[s2]["overall"]
            return float(o["tau"]), {"source": f"{rel}:{s2}", "e5_jev_sha256": e5_sha,
                                     "e5_timestamp": (d.get("machine") or {}).get("timestamp"),
                                     "significant": o.get("significant"),
                                     "indistinguishable": o.get("indistinguishable"), "rejected": rejected}
    return None


def resolve_tau(arg: str, s2: str = "deep-wide", jev_sha: str | None = None, board: str = "clean"
                ) -> tuple[float, dict[str, Any]]:
    """--tau: a number, or 'auto' = the E5 overall sweep optimum for *this* S2 and *this*
    Jev (sha256 must match ``jev_sha``). The full E5 file is tried first; if it exists but
    has no optimum yet (run in progress) this raises instead of silently using the quick
    file. Unusable files (other S2 / other Jev) are skipped with a warning; if none is
    usable, DEFAULT_TAU. ``board='garbage'``: the GarbageBench E5 optimum
    (``e5_router_garbage``, same checks, but an in-progress file only skips it) is tried
    first, then the clean one as above. Returns (tau, provenance dict)."""
    if arg != "auto":
        return float(arg), {"source": "cli"}
    rejected: list[str] = []
    if board == "garbage":
        hit = _tau_from_e5("e5_router_garbage", s2, jev_sha, rejected, strict=False)
        if hit is not None:
            return hit
    elif board != "clean":
        raise ValueError(f"board must be 'clean' or 'garbage', not {board!r}")
    hit = _tau_from_e5("e5_router", s2, jev_sha, rejected, strict=True)
    if hit is not None:
        return hit
    for r in rejected:
        warnings.warn(f"--tau auto: skipped {r}")
    return DEFAULT_TAU, {"source": "default", "rejected": rejected}


# ---------------------------------------------------------------- figures

def plot(res: Mapping[str, Any]) -> list[str]:
    """figures/e2_realtime_levels, e2_latency_heatmap, e2_reasons (png + pdf; +suffix for
    a non-default trace kind)."""
    sfx = suffix(res["config"]["latency"].get("kind", "live"))
    import matplotlib.pyplot as plt
    from ..viz import style as S
    S.apply_style("slide")
    out: list[str] = []
    rows = [r for r in res["summary"] if r["variant"] == "clean"]
    engines = list(dict.fromkeys(r["engine"] for r in rows))
    clock = (res["config"]["latency"].get("clock") or {})

    mixed = len(set(clock.values()) - {None}) > 1

    def lab_of(e: str) -> str:              # flag engines charged loaded wall time (LLMs) next to CPU-time ones
        return S.label_for(e) + (" (wall)" if mixed and clock.get(e) == "wall" else "")

    # 1. lines vs level: two panels (search & heuristics | System One, router, LLMs)
    groups = [[e for e in engines if not (e.startswith(("jev", "router", LLM_PREFIX)))],
              [e for e in engines if e.startswith(("jev", "router", LLM_PREFIX))]]
    mp_common = Counter(r["max_pieces"] for r in rows).most_common(1)[0][0] if rows else 0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    for ax, grp, title in zip(axes, groups, ("Search and heuristics", "System One, router, LLMs")):
        for e in grp:
            rr = sorted((r for r in rows if r["engine"] == e), key=lambda r: r["level"])
            x = [r["level"] for r in rr]
            y = [r["lines_mean"] for r in rr]
            c = S.color_for(e)
            mp = rr[0]["max_pieces"]
            lab = lab_of(e) + (f"  [≤{mp} pieces, n={rr[0]['n']}]" if mp != mp_common else "")
            nan = lambda v: np.nan if v is None else v
            ax.fill_between(x, [nan(r["lines_lo"]) for r in rr], [nan(r["lines_hi"]) for r in rr], color=c,
                            alpha=0.12, lw=0)
            ax.plot(x, y, "-o", color=c, label=lab, ms=6, mec="white", mew=1.5)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Gravity level (fixed)")
        ax.set_xticks(sorted({r["level"] for r in rows}))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10)
    axes[0].set_ylabel(f"Lines cleared (≤{mp_common} pieces)")
    n1 = all(r["n"] < 2 for r in rows)
    notes = (["n=1 per point, no CI"] if n1 else ["mean, t-95% CI band"]) \
        + (["(wall) = loaded wall-time latency"] if mixed else [])
    fig.suptitle("E2  Real-time Tetris: lines vs gravity level  (" + "; ".join(notes) + ")", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    out += map(str, S.savefig(fig, "e2_realtime_levels" + sfx))

    # 2. latency sweep heatmap
    sw = res.get("sweep") or {}
    if sw.get("cells"):
        lats, levs = sw["latencies_ms"], sw["levels"]
        grid = np.full((len(levs), len(lats)), np.nan)
        for c in sw["cells"]:
            grid[levs.index(c["level"]), lats.index(c["latency_ms"])] = c["lines_mean"]
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("seq", ["#F2F7F7", S.LIGHT_TEAL, S.TEAL, S.NAVY])
        fig, ax = plt.subplots(figsize=(9, 4.2))
        im = ax.imshow(grid, cmap=cmap, aspect="auto", origin="lower", vmin=0)
        vmax = np.nanmax(grid) if np.isfinite(grid).any() else 1
        for i in range(len(levs)):
            for j in range(len(lats)):
                v = grid[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=11,
                            color="white" if v > 0.55 * vmax else S.TEXT)
        ax.set_xticks(range(len(lats)), [f"{l:g}" for l in lats])
        ax.set_yticks(range(len(levs)), [str(l) for l in levs])
        ax.set_xlabel("Fixed decision latency (ms)")
        ax.set_ylabel("Gravity level")
        ax.grid(False)
        ax.set_title(f"E2  Deep search behind a fixed latency: lines cleared ({sw['max_pieces']} pieces max)")
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.outline.set_visible(False)
        cb.set_label("Mean lines")
        out += map(str, S.savefig(fig, "e2_latency_heatmap" + sfx))

    # 3. reasons: small multiples per engine, stacked fractions per level
    colors = {"executed": S.TEAL, "path_diverted": S.LIGHT_TEAL, "path_blocked": S.BLUE,
              "locked_during_input": S.ORANGE, "locked_before_answer": S.NAVY,
              "deadline_missed": S.GREY, "invalid_option": S.RED}
    present = [r for r in REASONS if any(r in x["reasons"] for x in rows)]
    ncol = 3
    nrow = math.ceil(len(engines) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.6 * nrow + 0.8), sharex=True, sharey=True,
                             squeeze=False)
    levels = sorted({r["level"] for r in rows})
    for ax, e in zip(axes.flat, engines):
        rr = {r["level"]: r for r in rows if r["engine"] == e}
        bottom = np.zeros(len(levels))
        for reason in present:
            v = np.array([rr[l]["reasons"].get(reason, 0.0) if l in rr else 0.0 for l in levels])
            ax.bar(range(len(levels)), v, bottom=bottom, color=colors[reason], width=0.8,
                   edgecolor="white", linewidth=1.0, label=reason.replace("_", " "))
            bottom += v
        for i, l in enumerate(levels):
            if l not in rr:
                ax.text(i, 0.5, "not run", rotation=90, ha="center", va="center", fontsize=9, color=S.GREY)
        ax.set_title(lab_of(e), fontsize=12)
        ax.set_xticks(range(len(levels)), [str(l) for l in levels])
        ax.set_ylim(0, 1)
    for ax in axes.flat[len(engines):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Level")
    for ax in axes[:, 0]:
        ax.set_ylabel("Fraction of pieces")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(present), fontsize=11, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("E2  What happened to each piece", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out += map(str, S.savefig(fig, "e2_reasons" + sfx))
    return out


# ------------------------------------------------------------------- main

def plan_for(name: str, quick: bool, part: str = "levels") -> tuple[list[int], int, tuple[int, ...]]:
    """(seeds, max_pieces, levels) for an engine in a part (levels | garbage)."""
    mode = "quick" if quick else "full"
    if part == "garbage":
        n, mp = PLAN[mode]["garbage"]
        return C.eval_seeds("tetris", n), mp, (QUICK_LEVELS["garbage"] if quick else LEVELS)
    if name.startswith(LLM_PREFIX):
        n, mp = PLAN[mode]["llm"]
        return C.eval_seeds("tetris", n), mp, (QUICK_LEVELS["llm"] if quick else LEVELS)
    n, mp = PLAN[mode]["fast"]
    if quick and (name == "deep-wide" or name.startswith("router:")):
        mp = QUICK_SLOW_PIECES
    return C.eval_seeds("tetris", n), mp, LEVELS


def _row(name: str, level: int, variant: str, eps: list[dict], mp: int) -> dict[str, Any]:
    return {"engine": name, "level": level, "variant": variant, "max_pieces": mp, **aggregate(eps)}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--tau", default="auto", help="router tau* (number or 'auto' = E5 optimum)")
    ap.add_argument("--engines", default=None, help="comma list overriding ENGINES ({tau} allowed)")
    ap.add_argument("--no-garbage", action="store_true")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="disable the exact decision cache")
    ap.add_argument("--trace-kind", default="traces", choices=TRACE_KINDS,
                    help="E1 trace key (traces_wall = loaded-machine wall time); non-default -> name suffix")
    ap.add_argument("--plot-only", action="store_true", help="re-draw figures from the results file")
    add_jev_args(ap)
    a = ap.parse_args(argv)
    exp = "e2_realtime" + ("" if a.live else suffix(a.trace_kind))
    if a.plot_only:
        res = C.load_results(exp, a.quick)
        print("\n".join(plot(res)))
        return res
    if a.live:
        warnings.warn("--live: latencies are real wall times on this (loaded) machine")
    m0 = C.machine_info()
    bank0 = EngineBank({}, a.run_tetris, jev_gen=pin_jev(a.run_tetris, a.jev_gen), jev_sha=a.jev_sha)
    jev_sha = C.engine_info(bank0.base("jev"))["sha256"]
    tmpl = [e for e in (a.engines.split(",") if a.engines else ENGINES) if "{tau}" in e]
    router_s2 = tmpl[0].split(":")[1] if tmpl else "deep-wide"
    tau, tau_info = resolve_tau(a.tau, router_s2, jev_sha)
    names = [e.format(tau=f"{tau:g}") for e in (a.engines.split(",") if a.engines else ENGINES)]
    # garbage part: E5's GarbageBench optimum if available (falls back to the clean tau*)
    g_tau, g_tau_info = (resolve_tau(a.tau, router_s2, jev_sha, board="garbage")
                         if a.tau == "auto" and not a.no_garbage else (tau, tau_info))
    g_names = [e.format(tau=f"{g_tau:g}") for e in GARBAGE_ENGINES if e.format(tau=f"{tau:g}") in names]
    sweep_on = not a.no_sweep
    need = bank0.leaves(names + g_names + (["deep"] if sweep_on else []))
    if a.live:
        traces, tmeta = None, {"mode": "live"}
    else:
        traces, tmeta = ensure_traces(need, a.quick, a.traces, a.run_tetris, a.trace_kind)
        tmeta["mode"] = "trace"
    bank = EngineBank(traces, a.run_tetris, cache=not a.no_cache, jev_gen=bank0.jev_gen, jev_sha=jev_sha)
    bank._base["jev"] = bank0.base("jev")           # the same loaded (pinned) Jev
    cfg = {"levels": LEVELS, "engines": names, "garbage_engines": [] if a.no_garbage else g_names,
           "tau_star": tau, "tau_source": tau_info["source"], "tau_info": tau_info,
           "tau_star_garbage": g_tau, "tau_info_garbage": g_tau_info,
           "latency_crn": "sample seeded by (leaf engine, game seed, --seed, piece index)",
           "ci": "Student-t 95% (none at n=1)", "plan": PLAN["quick" if a.quick else "full"],
           "quick_levels": QUICK_LEVELS if a.quick else None, "questions": ["action"],
           "sweep": None if not sweep_on else {"engine": "deep", "latencies_ms": SWEEP_LAT_MS,
                                               "levels": SWEEP_LEVELS},
           "seed": a.seed, "latency": tmeta, "decision_cache": bank.cache, "skip_optimisation": not a.live,
           "seed_base": C.EVAL_BASE["tetris"]}
    res: dict[str, Any] = {"engines": {}, "summary": [], "episodes": [], "sweep": None}
    t_start = time.perf_counter()

    def save() -> None:
        res["cache"] = bank.cache_stats()
        res["jev_pin"] = bank.jev_pin()
        res["elapsed_s"] = time.perf_counter() - t_start
        C.write_results(exp, res, a.quick, cfg, m0)

    parts = [("clean", names)] + ([] if a.no_garbage else [("garbage", g_names)])
    for variant, lst in parts:
        for name in lst:
            seeds, mp, levels = plan_for(name, a.quick, "levels" if variant == "clean" else "garbage")
            res["engines"].setdefault(name, bank.info(name))
            for lv in levels:
                t = time.perf_counter()
                eps = run_cell(bank, name, lv, seeds, mp, variant, a.seed)
                row = _row(name, lv, variant, eps, mp)
                res["summary"].append(row)
                res["episodes"] += map(public, eps)
                print(f"[{variant:7s}] {name:22s} L{lv:<2d} lines {row['lines_mean']:6.1f} "
                      f"pieces {row['pieces_mean']:5.1f} exec {row['reasons'].get('executed', 0):.2f} "
                      f"skip {row['skipped_call_frac']:.2f} ({time.perf_counter() - t:5.1f}s)", flush=True)
            save()
    if sweep_on:
        n, mp = PLAN["quick" if a.quick else "full"]["sweep"]
        seeds = C.eval_seeds("tetris", n)
        cells = []
        for lv in SWEEP_LEVELS:
            for L in SWEEP_LAT_MS:
                eps = [{"engine": f"deep@{L}ms", **run_episode(bank.fixed("deep", L), sd, lv, max_pieces=mp)}
                       for sd in seeds]
                row = {"engine": "deep", "latency_ms": L, "level": lv, **aggregate(eps)}
                cells.append(row)
                res["episodes"] += eps
                print(f"[sweep  ] deep @ {L:5d} ms  L{lv:<2d} lines {row['lines_mean']:6.1f} "
                      f"exec {row['reasons'].get('executed', 0):.2f}", flush=True)
        res["sweep"] = {"engine": "deep", "latencies_ms": list(SWEEP_LAT_MS), "levels": list(SWEEP_LEVELS),
                        "seeds": seeds, "max_pieces": mp, "cells": cells}
        res["engines"].setdefault("deep", bank.info("deep"))
    save()
    if res["jev_pin"]["champion_changed"]:
        warnings.warn(f"Jev champion moved during the run (used gen {res['jev_pin']['gen']}, "
                      f"now {res['jev_pin']['champion_at_end']}); results describe the pinned gen")
    figs = plot(C.load_results(exp, a.quick))
    path = C.results_path(exp, a.quick)
    print_summary(res, path, figs, cfg)
    return res


def print_summary(res: Mapping[str, Any], path: Any, figs: Sequence[str],
                  cfg: Mapping[str, Any] | None = None) -> None:
    rows = [r for r in res["summary"] if r["variant"] == "clean"]
    levels = sorted({r["level"] for r in rows})
    print(f"\nE2 lines (clean board) -> {path}")
    print(f"{'engine':24s}" + "".join(f"{'L' + str(l):>7s}" for l in levels))
    for e in dict.fromkeys(r["engine"] for r in rows):
        d = {r["level"]: r["lines_mean"] for r in rows if r["engine"] == e}
        print(f"{e:24s}" + "".join(f"{d[l]:7.1f}" if l in d else f"{'-':>7s}" for l in levels))
    g = [r for r in res["summary"] if r["variant"] == "garbage"]
    if g:
        print("garbage bench (real-time): " + ", ".join(f"{r['engine']}@L{r['level']}={r['lines_mean']:.1f}"
                                                      for r in g))
    jp = res.get("jev_pin") or {}
    print(f"jev gen {jp.get('gen')} sha {str(jp.get('sha256'))[:12]} (champion now {jp.get('champion_at_end')}); "
          f"tau* {(cfg or {}).get('tau_star')} from {(cfg or {}).get('tau_source')}"
          + (f"; garbage tau* {(cfg or {}).get('tau_star_garbage')} from "
             f"{((cfg or {}).get('tau_info_garbage') or {}).get('source')}" if g else ""))
    print(f"cache {res.get('cache')}; elapsed {res.get('elapsed_s', 0):.0f}s; figures {len(figs)} files")


if __name__ == "__main__":
    main()
