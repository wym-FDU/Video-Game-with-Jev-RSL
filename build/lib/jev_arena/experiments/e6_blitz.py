"""E6: Backgammon under a move clock (blitz).

Dice-matched matches (``backgammon.play_match``, consecutive games share the
dice with colours swapped; per-pair seed = ``eval_seeds("backgammon")[0] + pair``,
identical for every pairing and every clock) between engine pairs under move
clocks {10, 25, 100, 250, 1000, None} ms (quick: no 250). A move whose charged
latency exceeds the clock is forfeited to the session's deterministic fallback
(first canonical option). The 10/25 ms clocks are the ones that bind for the
anytime searches: their first chunk (8 best candidates by 1-ply) is always
searched, and that chunk almost always contains the exhaustive-search move, so
at >= 100 ms (CPU) the played moves are typically identical to no-clock. To
show this directly, every non-forced decision of an anytime engine under a
clock is compared with the exhaustive no-clock answer for the same state
(``stats.answer_changed_rate``; no-clock answers are cached per position, the
no-clock cell runs first and fills the cache, misses are computed by a shadow
call that is not charged to the engine).

Latency modes
-------------
trace (default)
    Non-anytime engines (jev, heuristic, random, llm-*) are wrapped in
    ``common.TraceLatency``: each decision is charged a latency sampled
    (seeded) from the E1 trace ``results/latency_traces.json``.
    Skip optimisation (does not change results): if the sampled latency
    exceeds the clock, ``BackgammonSession.step`` plays the fallback whatever
    the answer, so the (expensive, e.g. LLM) engine call is skipped
    (``meta["skipped_call"]``). Never enabled for ``random`` (its RNG stream
    would diverge). ``--no-skip`` disables it (for verification).

    Anytime engines (search2, jev-2ply = ``BackgammonSearch``) cannot be
    trace-replayed consistently: they size their own search to the budget
    ``time_fraction * move_time_ms``, so a latency drawn from an unrelated
    trace would contradict the work they actually did (a 1000-ms-clock search
    would be charged its no-clock latency, or vice versa). They therefore run
    *live with their own budget on the process CPU clock* (:class:`CpuClockAnytime`):
    the budget check inside the search and the charged latency both use
    ``time.process_time``, which excludes the time spent waiting for a core on
    the loaded machine. Search depth and charged latency are thus mutually
    consistent and (nearly) load-independent, and on the same metric as the
    E1 traces of the other CPU-bound engines (E1 ``auto`` = CPU time; LLMs =
    wall time). E1's ``search2@<ms>`` wall-clock traces are deliberately not
    used: replaying them would charge loaded-machine latency for a search
    whose depth was decided by a different (live) clock.
live (``--live``)
    Every engine is called bare and charged its real wall-clock latency
    (anytime engines use their native wall-clock budget). Inflated by load.

Engines missing from the trace file fall back to live wall-clock latency with a
warning (recorded per engine in ``latency_mode``).

Trace provenance: a full run refuses the quick E1 trace file and traces with
fewer than ``MIN_TRACE_N`` samples (override: ``--allow-quick-traces``). The
E1 ``metric`` (cpu / wall), ``load_mean`` and ``n`` of each trace are stored in
``config.engines[*].trace`` and per cell (``trace0`` / ``trace1``). LLM traces
are *wall* time (MLX runs on the GPU, so process CPU time does not measure its
work) and therefore load-dependent, unlike the CPU-time traces of the other
engines; per cell ``trace*.p_over_clock_scaled`` gives the forfeit probability
if those latencies were 2x / 5x lower (a load sensitivity readout).

Run::

    python -m jev_arena.experiments.e6_blitz --quick      # ~10 min on the loaded M4
    python -m jev_arena.experiments.e6_blitz              # full, see FULL_TIME_NOTE
    python -m jev_arena.experiments.e6_blitz --pairings jev:heuristic,random:jev --clocks 250,none
"""
from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Sequence

from . import common as C
from ..engines import search_backgammon as _sb
from ..games.backgammon import play_match
from ..jev import ChoiceAnswer, DecisionResult

NAME = "e6_blitz"
GAME = "backgammon"
CLOCKS: tuple[float | None, ...] = (10.0, 25.0, 100.0, 250.0, 1000.0, None)
QUICK_CLOCKS: tuple[float | None, ...] = (10.0, 25.0, 100.0, 1000.0, None)
MIN_TRACE_N = 50                       # full runs: minimum E1 samples per replayed trace
TRACE_SCALES = (0.5, 0.2)              # load-sensitivity readout for wall-metric traces
PAIRINGS: tuple[tuple[str, str], ...] = (
    ("jev", "heuristic"), ("jev-2ply", "jev"), ("jev-2ply", "heuristic"), ("search2", "heuristic"),
    ("llm-1.5b", "jev"), ("llm-7b", "jev"), ("random", "jev"))
ANYTIME = frozenset({"search2", "jev-2ply"})
# games per pairing (must be even: dice-matched colour pairs) and max_turns guard
GAMES = {"full": {"fast": 400, "search": 400, "llm": 40}, "quick": {"fast": 40, "search": 2, "llm": 2}}
MAX_TURNS = {"full": {"fast": 400, "search": 400, "llm": 160},
             "quick": {"fast": 400, "search": 400, "llm": 40}}   # quick llm: turn-capped (validation only)
FULL_TIME_NOTE = ("full run ~20 h at load 100-250 (measured quick: jev-2ply ~8-12 s/game, search2 ~8 s/game, "
                  "llm-7b no-clock ~120-220 s/game, llm-1.5b ~70 s/game, fast pairings ~0.3 s/game; "
                  "the 10/25 ms cells are cheaper); ~3 h on an idle M4. "
                  "Split with --pairings / --clocks, or --games-search 100 (~5 h).")


def kind(pair: tuple[str, str]) -> str:
    """'llm' if an LLM plays, else 'search' if an anytime engine plays, else 'fast'."""
    if any(n.startswith("llm-") for n in pair):
        return "llm"
    return "search" if any(n in ANYTIME for n in pair) else "fast"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def t_quantile(df: int, z: float = 1.959964) -> float:
    """Two-sided 95% Student-t quantile (Cornish-Fisher expansion; < 1e-3 abs error for df >= 9)."""
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def ppg_ci(xs: Sequence[float], min_n: int = 10) -> tuple[float | None, float | None, float | None]:
    """(mean, lo, hi) of points per game with a t-interval; CI is None for n < ``min_n``
    (backgammon points are coarse, so small samples often have zero variance)."""
    n = len(xs)
    if n == 0:
        return None, None, None
    m = sum(xs) / n
    if n < min_n:
        return m, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = t_quantile(n - 1) * sd / math.sqrt(n)
    return m, m - h, m + h


def parse_pairing(s: str) -> tuple[str, str]:
    """'a:b' or 'a/b' -> (a, b). '/' is needed when engine1 contains ':' (router:<s2>:<tau>);
    with ':' the split is at the last colon, so engine0 may be a router."""
    a, sep, b = s.partition("/") if "/" in s else s.rpartition(":")
    if not (a and sep and b):
        raise ValueError(f"bad pairing {s!r}; use a:b or a/b")
    return a.strip(), b.strip()


def parse_clock(s: str) -> float | None:
    """'none' / 'inf' -> no clock; otherwise a positive number of ms."""
    if s.strip().lower() in ("none", "inf"):
        return None
    v = float(s)
    if not v > 0:
        raise ValueError(f"clock must be > 0 ms (use 'none' for no clock), got {s!r}")
    return v


def pos_key(state: Mapping[str, Any]) -> tuple:
    """Hashable key of a backgammon decision state (position from the mover's view + dice)."""
    return (state["to_move"], tuple(state["board"]), state["bar_mover"], state["bar_opp"],
            state["off_mover"], state["off_opp"], tuple(state["dice"]))


# ------------------------------------------------------------ engine wrappers

class _CpuTime:
    """Stand-in for the ``time`` module inside search_backgammon: perf_counter -> CPU clock."""
    perf_counter = staticmethod(time.process_time)


@contextmanager
def cpu_clock_search() -> Iterator[None]:
    """Make ``BackgammonSearch``'s anytime budget run on the process CPU clock.

    Swaps the ``time`` name in ``engines.search_backgammon`` for the duration
    (single-threaded harness; restored in ``finally``)."""
    old = _sb.time
    _sb.time = _CpuTime
    try:
        yield
    finally:
        _sb.time = old


class CpuClockAnytime:
    """Anytime engine run on its own budget, charged its CPU time as ``sim_latency_ms``."""

    def __init__(self, engine: Any):
        self.engine, self.name = engine, engine.name
        self.provenance = {"latency": "cpu_clock_anytime"}

    def decide(self, state: dict, questions: Mapping[str, Any]) -> DecisionResult:
        c0, w0 = time.process_time(), time.perf_counter()
        with cpu_clock_search():
            res = self.engine.decide(state, questions)
        cpu = (time.process_time() - c0) * 1e3
        meta = {**(res.meta or {}), "sim_latency_ms": cpu, "wall_ms": (time.perf_counter() - w0) * 1e3,
                "skipped_call": False}
        return DecisionResult(res.answers, self.name, res.latency_ms, meta)


class Recorder:
    """Outermost wrapper: per-decision stats (answer validity, skips, search truncation).

    With ``shadow`` (the bare anytime engine) and a shared ``cache`` (pos_key ->
    exhaustive answer), each non-forced decision is compared with the no-clock
    answer for the same state: from the decision itself when there is no clock,
    else from the cache or an uncharged shadow call."""

    def __init__(self, engine: Any, shadow: Any = None, cache: dict | None = None):
        self.engine, self.name = engine, engine.name
        self.shadow, self.cache = shadow, cache if cache is not None else {}
        self.n = self.no_answer = self.invalid = self.skipped = self.truncated = self.searched_frac_n = 0
        self.compared = self.changed = self.shadow_calls = 0
        self.searched_frac = 0.0

    def _compare(self, state: dict, questions: Mapping[str, Any], cid: str | None) -> None:
        if len(questions["action"].options) < 2:
            return
        k = pos_key(state)
        if state.get("move_time_ms") is None:
            self.cache[k] = cid                     # exhaustive search: this *is* the reference
            return
        if k not in self.cache:
            self.shadow_calls += 1
            ref = self.shadow.decide({**state, "move_time_ms": None}, {"action": questions["action"]})
            a = ref.answers.get("action")
            self.cache[k] = a.choice if isinstance(a, ChoiceAnswer) else None
        self.compared += 1
        self.changed += cid != self.cache[k]

    def decide(self, state: dict, questions: Mapping[str, Any]) -> DecisionResult:
        res = self.engine.decide(state, questions)
        m = res.meta or {}
        self.n += 1
        a = res.answers.get("action")
        cid = a.choice if isinstance(a, ChoiceAnswer) else None
        if m.get("skipped_call"):
            self.skipped += 1
        elif cid is None:
            self.no_answer += 1
        elif cid not in questions["action"].options:
            self.invalid += 1
        if "searched" in m and m.get("candidates"):        # anytime search engines only
            self.truncated += bool(m.get("truncated"))
            self.searched_frac += m.get("searched", 0) / m["candidates"]
            self.searched_frac_n += 1
        if self.shadow is not None and "action" in questions:
            self._compare(state, questions, cid)
        return res

    def stats(self) -> dict[str, Any]:
        d = max(1, self.n)
        return {"decisions": self.n, "skipped_rate": self.skipped / d, "no_answer_rate": self.no_answer / d,
                "invalid_rate": self.invalid / d,
                "truncated_rate": self.truncated / self.searched_frac_n if self.searched_frac_n else None,
                "mean_searched_frac": self.searched_frac / self.searched_frac_n if self.searched_frac_n else None,
                "answer_changed_rate": self.changed / self.compared if self.compared else None,
                "answer_compared": self.compared, "shadow_calls": self.shadow_calls}


class EngineBank:
    """Builds every base engine once (one champion snapshot for the whole run) and
    wraps it per cell according to the latency mode."""

    def __init__(self, names: Sequence[str], live: bool, traces: Mapping[str, Sequence[float]] | None,
                 skip: bool = True, run: str | None = None, seed: int = 0, overrides: Mapping[str, Any] | None = None,
                 trace_sources: Mapping[str, Mapping[str, Any]] | None = None):
        self.live, self.traces, self.skip, self.run, self.seed = live, traces or {}, skip, run, seed
        self.sources = dict(trace_sources or {})
        self.base: dict[str, Any] = dict(overrides or {})
        jevs = [n for n in ("jev", "jev-2ply") if n in names and n not in self.base]
        if jevs:                                  # one champion snapshot for every jev engine
            self.base.update(self._jev_engines(jevs, run, seed))
        for n in names:
            if n != "random" and n not in self.base:
                self.base[n] = C.make_engine(GAME, n, run=run, seed=seed)
        self.mode = {n: self._mode(n) for n in names}
        for n, m in self.mode.items():
            if m == "live_fallback":
                warnings.warn(f"no {GAME} latency trace for {n!r}; charging live wall-clock latency")
        shas = {C.engine_info(e).get("sha256") for n, e in self.base.items() if n.startswith("jev")}
        if len(shas - {None}) > 1:
            raise RuntimeError(f"jev engines use different models: {shas}")
        self.caches: dict[str, dict] = {n: {} for n in names if n in ANYTIME}

    @staticmethod
    def _jev_engines(names: Sequence[str], run: str | None, seed: int) -> dict[str, Any]:
        """jev / jev-2ply built from a single ``load_jev`` (same gen + sha256 by construction)."""
        from ..engines.jev_backgammon import JevBackgammon, jev_search
        ref = C.load_jev(GAME, run)
        out: dict[str, Any] = {}
        for n in names:
            eng = jev_search(ref.model, name=n) if n == "jev-2ply" else JevBackgammon(ref.model, seed=seed, name=n)
            eng.provenance = {"engine": n, "game": GAME, **ref.info()}
            out[n] = eng
        return out

    def trace_info(self, n: str, clock: float | None = None) -> dict[str, Any] | None:
        """E1 provenance of the trace replayed for ``n`` (None if not trace-replayed); with a
        clock also P(sample > clock) and, for wall-metric traces, at TRACE_SCALES."""
        if self.mode.get(n) != "trace":
            return None
        xs, src = self.traces[n], self.sources.get(f"{GAME}:{n}", {})
        d: dict[str, Any] = {"n": len(xs), "metric": src.get("metric"), "load_mean": src.get("load_mean"),
                             "median_ms": C.lat_summary(xs)["median"]}
        if clock is not None:
            over = lambda s: sum(x * s > clock for x in xs) / len(xs)   # noqa: E731
            d["p_over_clock"] = over(1.0)
            if src.get("metric") == "wall":
                d["p_over_clock_scaled"] = {str(s): over(s) for s in TRACE_SCALES}
        return d

    def _mode(self, n: str) -> str:
        if self.live:
            return "live_wall"
        if n in ANYTIME:
            return "cpu_clock_anytime"
        return "trace" if n in self.traces else "live_fallback"

    def get(self, n: str, cell_seed: int) -> Recorder:
        eng = C.make_engine(GAME, "random", seed=cell_seed) if n == "random" else self.base[n]
        mode = self.mode[n]
        if mode == "cpu_clock_anytime":
            eng = CpuClockAnytime(eng)
        elif mode == "trace":
            bound = C.bg_clock_bound if self.skip and n != "random" else None
            eng = C.TraceLatency(eng, self.traces[n], seed=cell_seed, skip_if_over=bound)
        if n in self.caches:
            return Recorder(eng, shadow=self.base[n], cache=self.caches[n])
        return Recorder(eng)

    def info(self, n: str) -> dict[str, Any]:
        e = self.base.get(n) or C.make_engine(GAME, "random")
        d = {**C.engine_info(e), "latency_mode": self.mode[n]}
        if self.mode[n] == "trace":
            d["trace"] = {**C.lat_summary(self.traces[n]), **(self.trace_info(n) or {})}
        return d


# ------------------------------------------------------------------- cells

def run_cell(bank: EngineBank, pair: tuple[str, str], clock: float | None, n_games: int,
             base_seed: int, cell_seed: int, max_turns: int) -> dict[str, Any]:
    """One (pairing, clock) match; win rate etc. from engine0's (pair[0]) view."""
    e0, e1 = bank.get(pair[0], cell_seed), bank.get(pair[1], cell_seed + 50_000)
    load0, t0 = list(os.getloadavg()), time.perf_counter()
    m = play_match(e0, e1, base_seed, n_games, swap_colours=True, move_time_ms=clock, max_turns=max_turns)
    wall = time.perf_counter() - t0
    games = m["games"]
    lat0 = [v for g in games for v in g["lat0"]]
    lat1 = [v for g in games for v in g["lat1"]]
    forf = (lambda xs: (sum(v > clock for v in xs) / len(xs) if xs else 0.0) if clock is not None else 0.0)
    lo, hi = wilson(m["wins0"], n_games)
    ppg, plo, phi = ppg_ci([g["engine0_points"] for g in games])
    return {
        "pairing": f"{pair[0]} vs {pair[1]}", "engine0": pair[0], "engine1": pair[1], "clock_ms": clock,
        "n_games": n_games, "wins0": m["wins0"], "wins1": m["wins1"], "draws": m["draws"],
        "win_rate0": m["win_rate0"], "win_ci": [lo, hi], "ppg0": ppg, "ppg_ci": [plo, phi],
        "forfeit_rate0": forf(lat0), "forfeit_rate1": forf(lat1),
        "mean_ms0": m["mean_ms0"], "mean_ms1": m["mean_ms1"],
        "latency0": C.lat_summary(lat0), "latency1": C.lat_summary(lat1),
        "stats0": e0.stats(), "stats1": e1.stats(),
        "trace0": bank.trace_info(pair[0], clock), "trace1": bank.trace_info(pair[1], clock),
        "mean_turns": sum(g["turns"] for g in games) / max(1, n_games), "max_turns": max_turns,
        "wall_s": wall, "loadavg_start": load0, "loadavg_end": list(os.getloadavg()),
        "cell_seed": cell_seed,
        "games": [{"seed": g["seed"], "c0": g["engine0_colour"], "pts0": g["engine0_points"],
                   "turns": g["turns"]} for g in games],
    }


def table(cells: Sequence[Mapping[str, Any]]) -> list[str]:
    """Compact text table (one row per cell)."""
    def f(x: Any, s: str = ".2f") -> str:
        return "-" if x is None else format(x, s)
    rows = [f"{'pairing':<24}{'clock':>6}{'n':>5}{'win0':>6}{'95% CI':>13}{'ppg0':>7}"
            f"{'forf0':>7}{'forf1':>7}{'chg0':>6}{'ms0':>8}{'ms1':>8}"]
    for c in cells:
        ck = "inf" if c["clock_ms"] is None else f"{c['clock_ms']:.0f}"
        rows.append(f"{c['pairing']:<24}{ck:>6}{c['n_games']:>5}{f(c['win_rate0']):>6}"
                    f"{'[' + f(c['win_ci'][0]) + ',' + f(c['win_ci'][1]) + ']':>13}{f(c['ppg0'], '+.2f'):>7}"
                    f"{f(c['forfeit_rate0']):>7}{f(c['forfeit_rate1']):>7}"
                    f"{f((c.get('stats0') or {}).get('answer_changed_rate')):>6}"
                    f"{f(c['mean_ms0'], '.0f'):>8}{f(c['mean_ms1'], '.0f'):>8}")
    return rows


# ------------------------------------------------------------------ figure

_MARKERS = ("o", "s", "^", "v", "D", "P", "X", "h", "<", ">")
_DASHES = ("-", "--", "-.", ":")


def plot(cells: Sequence[Mapping[str, Any]], context: str = "slide"):
    """Win rate of engine0 vs move clock, one line per pairing (Wilson 95% CI bars).

    Colour = engine0 family, marker = pairing (unique), dash = n-th pairing of the
    same engine0; legend shows games per point; points with n < 10 are hollow."""
    import matplotlib.pyplot as plt
    from ..viz import style as S
    S.apply_style(context)
    fig, ax = plt.subplots(figsize=(10.0, 4.8) if context == "slide" else None)
    clocks = sorted({c["clock_ms"] for c in cells}, key=lambda x: math.inf if x is None else x)
    xpos = {ck: i for i, ck in enumerate(clocks)}
    pairs = list(dict.fromkeys(c["pairing"] for c in cells))
    seen: dict[str, int] = {}
    for k, p in enumerate(pairs):
        cs = sorted((c for c in cells if c["pairing"] == p), key=lambda c: xpos[c["clock_ms"]])
        e0, e1 = cs[0]["engine0"], cs[0]["engine1"]
        dash = _DASHES[seen.get(e0, 0) % len(_DASHES)]
        seen[e0] = seen.get(e0, 0) + 1
        dx = (k - (len(pairs) - 1) / 2) * 0.06                # dodge so CI bars do not overlap
        x = [xpos[c["clock_ms"]] + dx for c in cs]
        y = [c["win_rate0"] for c in cs]
        err = [[c["win_rate0"] - c["win_ci"][0] for c in cs], [c["win_ci"][1] - c["win_rate0"] for c in cs]]
        col = S.color_for(e0)
        ns = sorted({c["n_games"] for c in cs})
        small = max(ns) < 10
        ax.errorbar(x, y, yerr=err, color=col, ls=dash, marker=_MARKERS[k % len(_MARKERS)], ms=7,
                    lw=1.2 if small else 2, elinewidth=1, alpha=0.6 if small else 0.95,
                    ecolor=S.lighten(col, 0.45), mec=col if small else "white", mew=1.2,
                    mfc="white" if small else col,
                    label=f"{S.label_for(e0)} vs {S.label_for(e1)} (n={'/'.join(map(str, ns))})")
    ax.axhline(0.5, color=S.GREY, lw=0.8, ls=":", zorder=0)
    ax.set_xticks(range(len(clocks)), ["no clock" if c is None else f"{c:.0f} ms" for c in clocks])
    ax.set_xlim(-0.5, len(clocks) - 0.5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Move clock")
    ax.set_ylabel("Win rate of first engine")
    ax.set_title("Backgammon blitz: win rate vs move clock")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=S.TEXT)
    return fig


# -------------------------------------------------------------------- main

def load_checked_traces(path: str | None, quick: bool, allow_quick: bool
                        ) -> tuple[dict[str, list[float]], dict[str, dict], str]:
    """(backgammon traces, E1 sources, path). A full run refuses the quick E1 file
    (when no --traces is given) and traces with < MIN_TRACE_N samples unless
    ``allow_quick``; a quick run only warns."""
    from pathlib import Path
    import json
    tr, src = C.load_traces(path)
    sources = json.loads(Path(src).read_text()).get("sources", {})
    traces = tr.get(GAME, {})
    probs = []
    if path is None and Path(src).resolve() == C.traces_path(True).resolve():
        probs.append(f"only the quick E1 trace file exists ({src})")
    short = {n: len(v) for n, v in traces.items() if len(v) < MIN_TRACE_N}
    if short:
        probs.append(f"traces with < {MIN_TRACE_N} samples: {short}")
    if probs:
        msg = "; ".join(probs) + " (run a full E1: python -m jev_arena.experiments.e1_latency)"
        if quick or allow_quick:
            warnings.warn(msg)
        else:
            raise SystemExit(f"e6_blitz full run refused: {msg}; or pass --allow-quick-traces")
    return traces, sources, src


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--pairings", default=None,
                    help="comma list a:b or a/b (use '/' if engine1 contains ':'; default: all 7)")
    ap.add_argument("--clocks", default=None,
                    help="comma list of ms > 0 or 'none' (default: 10,25,100,250,1000,none; quick: no 250)")
    ap.add_argument("--games-fast", type=int, default=None)
    ap.add_argument("--games-search", type=int, default=None)
    ap.add_argument("--games-llm", type=int, default=None)
    ap.add_argument("--no-skip", action="store_true", help="disable the trace skip optimisation")
    ap.add_argument("--allow-quick-traces", action="store_true",
                    help="full run: accept the quick E1 trace file / traces with < MIN_TRACE_N samples")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    machine_start = C.machine_info()
    try:
        pairs = tuple(parse_pairing(p) for p in a.pairings.split(",")) if a.pairings else PAIRINGS
        clocks = (tuple(parse_clock(s) for s in a.clocks.split(",")) if a.clocks
                  else QUICK_CLOCKS if a.quick else CLOCKS)
    except ValueError as e:
        ap.error(str(e))
    # no-clock first: its exhaustive answers fill the anytime answer cache (results do not depend on order)
    clocks = tuple(sorted(dict.fromkeys(clocks), key=lambda c: -1.0 if c is None else c))
    mode = "quick" if a.quick else "full"
    ng = dict(GAMES[mode])
    for k in ng:
        if getattr(a, f"games_{k}") is not None:
            ng[k] = getattr(a, f"games_{k}")
    if any(v < 2 or v % 2 for v in ng.values()):
        ap.error(f"game counts must be even and >= 2 (dice-matched colour pairs), got {ng}")
    traces, sources, tsrc = None, None, None
    if not a.live:
        traces, sources, tsrc = load_checked_traces(a.traces, a.quick, a.allow_quick_traces)
    names = list(dict.fromkeys(n for p in pairs for n in p))
    bank = EngineBank(names, a.live, traces, skip=not a.no_skip, run=a.run_backgammon, seed=a.seed,
                      trace_sources=sources)
    base_seed = C.eval_seeds(GAME, 1)[0]
    max_turns = MAX_TURNS[mode]
    config = {"pairings": [list(p) for p in pairs], "clocks_ms": list(clocks), "games": ng,
              "max_turns": max_turns, "latency": "live" if a.live else "trace", "skip": not a.no_skip,
              "traces_path": tsrc, "min_trace_n": MIN_TRACE_N, "allow_quick_traces": a.allow_quick_traces,
              "base_seed": base_seed, "seed": a.seed,
              "engines": {n: bank.info(n) for n in names}, "full_time_note": FULL_TIME_NOTE,
              "anytime_note": "search2/jev-2ply: own budget = time_fraction*clock on the process CPU clock "
                              "(trace mode) or wall clock (live); charged latency = same clock; "
                              "answer_changed_rate = share of non-forced decisions whose answer differs "
                              "from the exhaustive no-clock answer for the same position",
              "llm_note": "llm-* traces are E1 wall time (GPU work; see trace.metric/load_mean) and "
                          "load-dependent; trace*.p_over_clock_scaled = forfeit prob. at 2x/5x lower latency",
              "ppg_ci": "Student-t 95% over games; null for n < 10"}
    cells: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for pi, pair in enumerate(pairs):
        kd = kind(pair)
        for ck in clocks:
            # same engine/trace seeds at every clock: cells differ only by the clock (paired across clocks)
            cell = run_cell(bank, pair, ck, ng[kd], base_seed, 10_000 * a.seed + 100 * pi, max_turns[kd])
            cells.append(cell)
            print(table([cell])[1], f"({cell['wall_s']:.0f}s)", flush=True)
            C.write_results(NAME, {"complete": False, "cells": cells, "table": table(cells)}, a.quick,
                            config, machine_start)
    order = {ck: i for i, ck in enumerate(sorted(clocks, key=lambda c: math.inf if c is None else c))}
    cells.sort(key=lambda c: (pairs.index((c["engine0"], c["engine1"])), order[c["clock_ms"]]))
    payload = {"complete": True, "elapsed_s": time.perf_counter() - t0, "cells": cells, "table": table(cells)}
    path = C.write_results(NAME, payload, a.quick, config, machine_start)
    print("\n".join(table(cells)))
    print(f"-> {path}  ({payload['elapsed_s']:.0f}s, load {os.getloadavg()[0]:.0f})")
    if not a.no_plot:
        from ..viz.style import savefig
        figs = savefig(plot(cells), NAME + ("_quick" if a.quick else ""))
        print("figures:", ", ".join(str(p) for p in figs))
    return payload


if __name__ == "__main__":
    main()
