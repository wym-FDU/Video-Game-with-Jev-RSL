"""E3: RSL learning curves (registry metrics + independent re-evaluation of every generation).

Two sources, both per generation:

1. **Registry** (``runs/<game>/<run>/registry.json``, read-only, runs may still be
   training: only registered generations are read, the file is replaced atomically).
   Tetris: GarbageBench mean/median (RSL held-out seeds 0..), clean turn-based and
   real-time lines (levels 0/9/19, *live* latency measured during training under
   load), agreement with the run's teacher on the held-out labelled set, ECEs,
   relabel counts, DAgger / outcome dataset sizes, wall time per phase, gate.
   Backgammon: win rate vs Random / vs Heuristic with Wilson CIs, ppg, Noul Brier /
   ECE, games trained, gate (mean paired points with CI), promotions.
2. **Re-evaluation** of EVERY saved generation (promoted or not) on a fixed set of
   E3 seeds (``common.eval_seeds``; disjoint from all RSL seeds). Greedy engines,
   turn-based, so results do not depend on machine load.
   Tetris: ``bench_n`` GarbageBench seeds + ``clean_n`` clean ``clean_pieces``-piece
   episodes; Backgammon: ``bg_pairs`` dice-matched pairs vs the Heuristic (colours
   swapped, i.e. 2 * bg_pairs games). Cached per (run, gen, sha256, eval config) in
   ``results/e3_cache/`` so re-runs only evaluate new generations.
   CIs of means (bench / clean lines, ppg, pair points) are 95 % Student-t intervals
   over seeds (games), null when n < 3 (e.g. quick mode's 2 clean seeds).

Quick mode uses prefixes of the same seed lists (8 GarbageBench + 2 clean 300-piece
seeds, 50 BG pairs) and at most ``--max-gens`` (default 4) generations per run
(gen 0, current champion, last, evenly spaced). Full mode evaluates all generations.

CLI::

    python -m jev_arena.experiments.e3_curves [--quick] [--max-gens K] [--no-reeval]
        [--runs tetris/main-deep,tetris/main-search2,backgammon/main]

Expected time (M4 at load ~100, single process): quick ~1 min (3-4 s per Tetris gen,
~20 s per Backgammon gen); full ~20-40 s per Tetris generation and ~1.5 min per
Backgammon generation, i.e. ~45-60 min for 2 x 20 Tetris + 20 Backgammon generations.
Cached generations cost nothing, so a re-run after each new generation takes ~1-2 min.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import common as C
from ..rsl.gate import wilson_interval

CACHE = C.RESULTS / "e3_cache"
DEFAULT_RUN_LIST = ("tetris/main-deep", "tetris/main-search2", "backgammon/main")
EVAL_CFG = {
    False: {"bench_n": 32, "clean_n": 8, "clean_pieces": 500, "bg_pairs": 200},
    True: {"bench_n": 8, "clean_n": 2, "clean_pieces": 300, "bg_pairs": 50},
}
CLEAN_OFFSET = 1_000          # clean seeds = eval_seeds('tetris', n, offset=CLEAN_OFFSET)
GATE_KEYS = ("n", "mean", "sd", "ci_low", "ci_high", "lcb", "p_sign", "p_boot", "rounds",
             "promote", "forced_first", "wins", "losses", "ties")


# --------------------------------------------------------------- registry

def read_registry(game: str, run: str, root: Path = C.RUNS) -> dict | None:
    """Registry + rsl_config of a run (None if the run does not exist). Never writes."""
    d = Path(root) / game / run
    p = d / "registry.json"
    if not p.exists():
        return None
    reg = json.loads(p.read_text())
    cfgp = d / "rsl_config.json"
    reg["_config"] = json.loads(cfgp.read_text()) if cfgp.exists() else {}
    reg["_mtime"] = p.stat().st_mtime
    return reg


def gate_row(gate: Mapping[str, Any] | None) -> dict | None:
    return None if not gate else {k: gate.get(k) for k in GATE_KEYS}


def _wall_s(m: Mapping[str, Any]) -> float | None:
    t = m.get("time_s") or {}
    vals = [v for v in t.values() if isinstance(v, (int, float))]
    return float(sum(vals)) if vals else None


def _base_row(e: Mapping[str, Any], champion: int | None) -> dict:
    m = e.get("metrics") or {}
    return {"gen": e["gen"], "parent": e.get("parent"), "promoted": bool(e.get("promoted")),
            "is_champion": e["gen"] == champion, "sha256": e.get("model_sha256"),
            "created_at": e.get("created_at"), "gate": gate_row(m.get("gate")),
            "wall_s": _wall_s(m), "time_s": m.get("time_s")}


def tetris_rows(reg: Mapping[str, Any]) -> list[dict]:
    """Per-generation Tetris metrics from a registry (missing fields -> None)."""
    rows = []
    for e in reg.get("generations", []):
        m = e.get("metrics") or {}
        b, t = m.get("bench") or {}, m.get("train") or {}
        r = _base_row(e, reg.get("champion"))
        r |= {k: b.get(k) for k in ("bench_mean", "bench_median", "bench_pieces", "clean_mean",
                                    "clean_frac", "rt_l0", "rt_l9", "rt_l19", "rt_l0_frac",
                                    "rt_l9_frac", "rt_l19_frac", "agree", "choice_ece", "conf_ece",
                                    "mean_maxprob", "danger_brier", "danger_ece", "lat_median_ms")}
        r["bench_ci"] = None            # the registry stores no per-seed bench lines
        r |= {k: t.get(k) for k in ("decisions", "relabelled", "dagger_size", "outcome_size",
                                    "acc_vs_teacher", "play_agree_on_relabelled", "loss_policy")}
        r["train_time_s"] = t.get("time_s")
        rows.append(r)
    return rows


def bg_rows(reg: Mapping[str, Any]) -> list[dict]:
    """Per-generation Backgammon metrics; Wilson CIs recomputed from win rate x games."""
    rows = []
    for e in reg.get("generations", []):
        m = e.get("metrics") or {}
        b, t = m.get("bench") or {}, m.get("train") or {}
        r = _base_row(e, reg.get("champion"))
        for key, sub in (("random", "random"), ("heur", "heur")):
            s = b.get(sub) or {}
            wr, n = b.get(f"wr_{key}"), s.get("games")
            r[f"wr_{key}"], r[f"ppg_{key}"], r[f"games_{key}"] = wr, b.get(f"ppg_{key}"), n
            r[f"wr_{key}_ci"] = (list(wilson_interval(round(wr * n), n)) if wr is not None and n
                                 else s.get("wr_ci"))
        r |= {"games_trained": b.get("games_trained"), "brier": b.get("brier"), "ece": b.get("ece"),
              "lat_ms": b.get("lat_ms"), "train_games": t.get("games"),
              "league_games": t.get("league_games"), "alpha": t.get("alpha")}
        rows.append(r)
    return rows


# ------------------------------------------------------------ re-evaluation

# Two-sided 95 % Student-t quantiles t_{0.975, df}, df = 1..30 (no scipy in the venv).
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179,
         2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064,
         2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
MIN_CI_N = 3                  # fewer values -> CI reported as null


def t975(df: int) -> float:
    """t_{0.975, df}: table for df <= 30, else the Cornish-Fisher expansion (error < 1e-3)."""
    if df < 1:
        raise ValueError("df >= 1")
    if df <= len(_T975):
        return _T975[df - 1]
    z = 1.959964
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def t_ci(xs: Sequence[float], min_n: int = MIN_CI_N) -> list[float] | None:
    """95 % Student-t CI of the mean, or None when fewer than ``min_n`` values."""
    a = np.asarray(xs, float)
    if a.size < max(2, min_n):
        return None
    h = t975(a.size - 1) * float(a.std(ddof=1)) / np.sqrt(a.size)
    return [float(a.mean()) - h, float(a.mean()) + h]


def summarize(game: str, res: dict) -> dict:
    """(Re)derive mean / CI fields from the per-seed values (also applied to cached rows,
    so caches written with older CI formulas stay consistent)."""
    if game == "tetris":
        res["bench_mean"] = float(np.mean(res["bench_lines"]))
        res["bench_ci"] = t_ci(res["bench_lines"])
        res["clean_mean"] = float(np.mean(res["clean_lines"]))
        res["clean_ci"] = t_ci(res["clean_lines"])
    else:
        pts = res["points"]
        pair = [pts[i] + pts[i + 1] for i in range(0, len(pts), 2)]
        res["ppg"], res["ppg_ci"] = float(np.mean(pts)), t_ci(pts)
        res["pair_mean"], res["pair_ci"] = float(np.mean(pair)), t_ci(pair)
    res["ci_method"] = f"student-t 95 % (null if n < {MIN_CI_N})"
    return res

def _cfg_hash(cfg: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def cache_path(game: str, run: str, gen: int, sha: str, cfg: Mapping[str, Any],
               root: Path = CACHE) -> Path:
    return Path(root) / f"{game}__{run}__g{gen:03d}__{sha[:16]}__{_cfg_hash(cfg)}.json"


def cached(path: Path, compute: Callable[[], dict]) -> tuple[dict, bool]:
    """(result, from_cache). Writes ``compute()`` atomically to ``path`` on a miss."""
    if path.exists():
        return json.loads(path.read_text()), True
    res = compute()
    C.write_json_atomic(path, res)
    return res, False


def tetris_seeds(cfg: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    return (C.eval_seeds("tetris", cfg["bench_n"]),
            C.eval_seeds("tetris", cfg["clean_n"], offset=CLEAN_OFFSET))


def reeval_tetris(engine: Any, cfg: Mapping[str, Any]) -> dict:
    """GarbageBench + clean turn-based lines per seed, with mean and 95 % CI."""
    from ..games.tetris import play_episode
    from ..rsl.tetris_rsl import bench_episode
    bseeds, cseeds = tetris_seeds(cfg)
    t0 = time.perf_counter()
    bench = [bench_episode(engine, s) for s in bseeds]
    clean = [play_episode(engine, s, questions=("action",), realtime=False,
                          max_pieces=cfg["clean_pieces"]) for s in cseeds]
    bl = [float(r["lines"]) for r in bench]
    cl = [float(r["lines"]) for r in clean]
    return summarize("tetris", {
            "bench_seeds": bseeds, "bench_lines": bl, "bench_pieces": [r["pieces"] for r in bench],
            "bench_median": float(np.median(bl)), "clean_seeds": cseeds, "clean_lines": cl,
            "clean_frac": float(np.mean(cl)) / (0.4 * cfg["clean_pieces"]),
            "clean_topouts": int(sum(r["topped_out"] for r in clean)),
            "eval_s": time.perf_counter() - t0})


def reeval_backgammon(engine: Any, opponent: Any, cfg: Mapping[str, Any]) -> dict:
    """Dice-matched pairs vs ``opponent`` (same seed, colours swapped), turn-based."""
    from ..games.backgammon import play_game
    seeds = C.eval_seeds("backgammon", cfg["bg_pairs"])
    t0 = time.perf_counter()
    pts: list[float] = []
    for s in seeds:
        a = play_game((engine, opponent), s, ask_heads=False, move_time_ms=None)
        b = play_game((opponent, engine), s, ask_heads=False, move_time_ms=None)
        pts += [float(a["score"]), float(-b["score"])]
    wins, n = int(sum(p > 0 for p in pts)), len(pts)
    return summarize("backgammon", {
            "seeds": seeds, "points": pts, "games": n, "wins": wins,
            "draws": int(sum(p == 0 for p in pts)), "win_rate": wins / max(1, n),
            "wr_ci": list(wilson_interval(wins, n)), "eval_s": time.perf_counter() - t0})


def select_gens(gens: Sequence[int], champion: int | None, k: int | None) -> list[int]:
    """All gens if k is None, else <= k of them: first, champion, last, then evenly spaced."""
    gens = sorted(gens)
    if k is None or len(gens) <= k:
        return gens
    pick = list(dict.fromkeys(g for g in (gens[0], champion, gens[-1]) if g in gens))[:k]
    rest = [g for g in gens if g not in pick]
    n = k - len(pick)
    for i in np.linspace(0, len(rest) - 1, n + 2)[1:-1] if n > 0 else ():
        g = rest[int(round(i))]
        pick.append(g if g not in pick else next(x for x in rest if x not in pick))
    return sorted(pick)


def reeval_run(game: str, run: str, reg: Mapping[str, Any], cfg: Mapping[str, Any],
               max_gens: int | None, log: Callable[[str], None] = print) -> list[dict]:
    """Re-evaluate (cached) the selected generations of one run."""
    gens = [e["gen"] for e in reg.get("generations", [])]
    sha_of = {e["gen"]: e.get("model_sha256", "") for e in reg.get("generations", [])}
    opp = C.make_engine("backgammon", "heuristic") if game == "backgammon" else None
    out = []
    for g in select_gens(gens, reg.get("champion"), max_gens):
        path = cache_path(game, run, g, sha_of[g], cfg)
        info: dict[str, Any] = {}

        def compute() -> dict:
            eng = C.make_engine(game, f"jev-gen{g}", run=run)
            info.update(C.engine_info(eng))
            if info.get("sha256") != sha_of[g]:
                warnings.warn(f"{game}/{run} gen {g}: file sha {info.get('sha256')} != registry")
            res = reeval_tetris(eng, cfg) if game == "tetris" else reeval_backgammon(eng, opp, cfg)
            return {"game": game, "run": run, "gen": g, "engine": info, "eval_config": dict(cfg),
                    "loadavg": list(os.getloadavg()), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    **res}

        res, hit = cached(path, compute)
        res = summarize(game, res)
        res["cache"] = {"path": str(path.relative_to(C.ROOT)), "hit": hit}
        out.append(res)
        tag = " (cached)" if hit else f" ({res['eval_s']:.0f} s)"
        if game == "tetris":
            ci = res["bench_ci"] or [float("nan")] * 2
            log(f"[e3] {run} gen {g}: bench {res['bench_mean']:.1f} [{ci[0]:.1f},"
                f"{ci[1]:.1f}] clean {res['clean_mean']:.1f}{tag}")
        else:
            log(f"[e3] {run} gen {g}: vs heuristic wr {res['win_rate']:.3f} "
                f"[{res['wr_ci'][0]:.3f},{res['wr_ci'][1]:.3f}] ppg {res['ppg']:+.3f}{tag}")
    return out
# ------------------------------------------------------------------ figures

RUN_COLORS = {"main-deep": "#D9731A", "main-search2": "#1F3864"}
RUN_MARKERS = {"main-deep": "o", "main-search2": "s"}


def run_color(run: str, i: int = 0) -> str:
    from ..viz.style import PALETTE
    return RUN_COLORS.get(run, PALETTE[(i + 1) % len(PALETTE)])


def run_label(game: str, entry: Mapping[str, Any]) -> str:
    t = entry.get("teacher")
    return f"{entry['run']} (teacher: {t})" if t else entry["run"]


def _xy(rows: Sequence[Mapping], key: str, scale: float = 1.0):
    pts = [(r["gen"], r[key] * scale, r.get("promoted", True)) for r in rows
           if r.get(key) is not None]
    return ([p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts])


def plot_series(ax: Any, rows: Sequence[Mapping], key: str, color: str, *, ci: str | None = None,
                ls: str = "-", marker: str = "o", label: str | None = None, scale: float = 1.0,
                markers: bool = True, lw: float | None = None, dx: float = 0.0) -> None:
    """Line over generations (x dodged by ``dx``); CI (``ci`` key = [lo, hi]) as a band plus
    per-point bars; filled marker = promoted, open marker = rejected."""
    x, y, prom = _xy(rows, key, scale)
    if not x:
        return
    x = [v + dx for v in x]
    ax.plot(x, y, ls=ls, color=color, label=label or "_", lw=lw, zorder=3)
    if ci:
        b = [(r["gen"] + dx, r[ci][0] * scale, r[ci][1] * scale) for r in rows
             if r.get(ci) and r[ci][0] is not None]
        if len(b) > 1:
            ax.fill_between([v[0] for v in b], [v[1] for v in b], [v[2] for v in b],
                            color=color, alpha=0.12, lw=0, zorder=2)
        for xv, lo, hi in b:
            ax.plot([xv, xv], [lo, hi], color=color, lw=1.4, alpha=0.7, zorder=3,
                    solid_capstyle="round")
    if markers:
        for xi, yi, p in zip(x, y, prom):
            ax.plot([xi], [yi], marker=marker, ms=7, color=color, mec=color, mew=1.6,
                    mfc=color if p else "white", ls="none", zorder=4)


def _int_x(ax: Any, gens: Sequence[int] = ()) -> None:
    """Integer generation ticks; x range = all generations +- 0.5."""
    from matplotlib.ticker import MaxNLocator
    if gens:
        lo, hi = min(gens), max(gens)
        ax.set_xlim(lo - 0.5, hi + 0.5)
        if hi - lo <= 20:
            ax.set_xticks(range(lo, hi + 1))
            return ax.set_xlabel("generation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("generation")


def _gens(ents: Sequence[Mapping]) -> list[int]:
    return [r["gen"] for e in ents for r in e["registry"]]


def _legend_handles(entries: Sequence[tuple[str, str, str]], extra: bool = True) -> list:
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, ms=7, label=l) for l, c, m in entries]
    if extra:
        g = "#404040"
        h += [Line2D([], [], color=g, marker="o", ms=7, ls="none", label="promoted"),
              Line2D([], [], color=g, marker="o", ms=7, mfc="white", ls="none", label="rejected"),
              Line2D([], [], color=g, ls="-", label="E3 re-eval (95 % CI)"),
              Line2D([], [], color=g, ls="--", lw=1.2, label="RSL registry")]
    return h


def _reeval_rows(entry: Mapping[str, Any]) -> list[dict]:
    prom = {r["gen"]: r["promoted"] for r in entry["registry"]}
    return [{**r, "promoted": prom.get(r["gen"], True)} for r in entry.get("reeval", [])]


def plot_tetris(runs: Mapping[str, Mapping], quick: bool) -> list[Path]:
    import matplotlib.pyplot as plt
    from ..viz.style import apply_style, savefig
    ents = [e for e in runs.values() if e["game"] == "tetris"]
    if not ents:
        return []
    apply_style("slide")
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.2))
    handles = []
    for i, e in enumerate(ents):
        c, mk, reg, rv = run_color(e["run"], i), RUN_MARKERS.get(e["run"], "D"), e["registry"], _reeval_rows(e)
        dx = 0.08 * (i - (len(ents) - 1) / 2)
        handles.append((run_label("tetris", e), c, mk))
        ax = axs[0, 0]
        plot_series(ax, reg, "bench_mean", c, ls="--", marker=mk, markers=not rv, lw=1.2, dx=dx)
        plot_series(ax, rv, "bench_mean", c, ci="bench_ci", marker=mk, dx=dx)
        ax = axs[0, 1]
        plot_series(ax, rv, "clean_frac", c, marker=mk, ci=None, dx=dx)
        plot_series(ax, reg, "rt_l19_frac", c, ls=":", marker=mk, markers=False, lw=1.6, dx=dx)
        plot_series(axs[0, 2], reg, "agree", c, ls="--", marker=mk, lw=1.2, dx=dx)
        plot_series(axs[1, 0], reg, "relabelled", c, ls="--", marker=mk, scale=1e-3, lw=1.2, dx=dx)
        plot_series(axs[1, 1], reg, "dagger_size", c, ls="--", marker=mk, scale=1e-3, lw=1.2, dx=dx)
        plot_series(axs[1, 2], reg, "wall_s", c, ls="--", marker=mk, scale=1 / 60, lw=1.2, dx=dx)
    cfg = EVAL_CFG[quick]
    titles = [(f"GarbageBench lines ({cfg['bench_n']} E3 seeds)", "lines cleared"),
              (f"Clean {cfg['clean_pieces']}-piece (solid) / real-time L19 (dotted)", "fraction of line cap"),
              ("Agreement with teacher (held-out set)", "top-1 agreement"),
              ("Relabelled decisions", "thousands per generation"),
              ("DAgger training set", "thousands of decisions"),
              ("Wall time per generation", "minutes")]
    for ax, (t, yl) in zip(axs.flat, titles):
        ax.set_title(t, fontsize=13)
        ax.set_ylabel(yl)
        _int_x(ax, _gens(ents))
        ax.set_ylim(bottom=0)
    axs[0, 1].set_ylim(0, 1.05)
    axs[0, 2].set_ylim(0, 1)
    fig.legend(handles=_legend_handles(handles), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04),
               fontsize=11)
    fig.tight_layout()
    return savefig(fig, ("quick/" if quick else "") + "e3_tetris_curve")


def plot_backgammon(runs: Mapping[str, Mapping], quick: bool) -> list[Path]:
    import matplotlib.pyplot as plt
    from ..viz.style import GREY, NAVY, TEAL, apply_style, savefig
    ents = [e for e in runs.values() if e["game"] == "backgammon"]
    if not ents:
        return []
    apply_style("slide")
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for e in ents[:1]:
        reg, rv = e["registry"], _reeval_rows(e)
        ax = axs[0, 0]
        plot_series(ax, reg, "wr_random", GREY, ls="--", marker="s", ci="wr_random_ci", lw=1.2,
                    label="vs Random (registry)", dx=-0.07)
        plot_series(ax, reg, "wr_heur", NAVY, ls="--", ci="wr_heur_ci", lw=1.2,
                    label="vs Heuristic (registry)", dx=-0.07)
        plot_series(ax, rv, "win_rate", NAVY, ci="wr_ci", marker="D", label="vs Heuristic (E3 re-eval)", dx=0.07)
        ax.axhline(0.5, color="#C9D3DF", lw=1, zorder=1)
        ax.set(ylim=(0, 1.02), ylabel="win rate (Wilson 95 % CI)")
        ax = axs[0, 1]
        plot_series(ax, reg, "ppg_heur", NAVY, ls="--", lw=1.2, label="registry", dx=-0.07)
        plot_series(ax, rv, "ppg", NAVY, ci="ppg_ci", marker="D", label="E3 re-eval", dx=0.07)
        ax.axhline(0, color="#C9D3DF", lw=1, zorder=1)
        ax.set_ylabel("points per game vs Heuristic")
        plot_series(axs[1, 0], reg, "games_trained", TEAL, ls="--", scale=1e-3, lw=1.2)
        axs[1, 0].set(ylabel="self-play games (thousands)", ylim=(0, None))
        plot_series(axs[1, 1], reg, "brier", NAVY, ls="--", lw=1.2, label="Brier")
        plot_series(axs[1, 1], reg, "ece", TEAL, ls="--", marker="^", lw=1.2, label="ECE")
        axs[1, 1].set(ylabel="Noul 'win' calibration error", ylim=(0, None))
        fig.suptitle(f"Backgammon RSL: {e['run']} (champion gen {e['champion']})", x=0.01,
                     ha="left", fontsize=16, fontweight="bold", color="#404040")
    titles = ["Win rate", "Points per game vs Heuristic", "Training games (cumulative)",
              "Calibration of P(win) (registry bench)"]
    for ax, t in zip(axs.flat, titles):
        ax.set_title(t, fontsize=13)
        _int_x(ax, _gens(ents[:1]))
        if any(l.get_label()[:1] != "_" for l in ax.get_lines()):
            ax.legend(loc="best", fontsize=11)
    fig.tight_layout()
    return savefig(fig, ("quick/" if quick else "") + "e3_backgammon_curve")


def plot_gate(runs: Mapping[str, Mapping], quick: bool) -> list[Path]:
    import matplotlib.pyplot as plt
    from ..viz.style import NAVY, apply_style, savefig
    ents = list(runs.values())
    if not ents:
        return []
    apply_style("slide")
    fig, axs = plt.subplots(1, len(ents), figsize=(5 * len(ents), 4.6), squeeze=False)
    for i, (ax, e) in enumerate(zip(axs[0], ents)):
        c = run_color(e["run"], i) if e["game"] == "tetris" else NAVY
        for r in e["registry"]:
            g = r.get("gate")
            if not g or g.get("mean") is None:
                continue
            lo, hi = g.get("ci_low"), g.get("ci_high")
            if lo is not None and hi is not None:
                ax.plot([r["gen"]] * 2, [lo, hi], color=c, lw=2.2, solid_capstyle="round", zorder=3)
            ax.plot([r["gen"]], [g["mean"]], marker="D" if g.get("forced_first") else "o", ms=8,
                    color=c, mec=c, mew=1.6, mfc=c if r["promoted"] else "white", ls="none", zorder=4)
            if (g.get("rounds") or 1) > 1:
                ax.annotate(f"{g['rounds']}r", (r["gen"], hi if hi is not None else g["mean"]),
                            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9,
                            color="#404040")
        ax.axhline(0, color="#7F7F7F", lw=1, zorder=1)
        unit = "lines" if e["game"] == "tetris" else "points"
        ax.set_title(f"{e['game']}/{e['run']}", fontsize=13)
        ax.set_ylabel(f"candidate - champion ({unit} / pair)")
        _int_x(ax, _gens([e]))
        if not any(r.get("gate") for r in e["registry"]):
            ax.text(0.5, 0.5, "no gate yet (gen 0 only)", transform=ax.transAxes, ha="center",
                    va="center", color="#7F7F7F")
            ax.set_yticks([])
    from matplotlib.lines import Line2D
    g = "#404040"
    fig.legend(handles=[Line2D([], [], color=g, marker="o", ms=8, ls="none", label="promoted"),
                        Line2D([], [], color=g, marker="o", ms=8, mfc="white", ls="none", label="rejected"),
                        Line2D([], [], color=g, marker="D", ms=8, ls="none", label="forced first gen"),
                        Line2D([], [], color=g, lw=2.2, label="95 % CI (expanded bootstrap); 'kr' = k rounds")],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=11)
    fig.tight_layout()
    return savefig(fig, ("quick/" if quick else "") + "e3_gate")


# --------------------------------------------------------------------- main

def collect(run_list: Sequence[str], quick: bool, reeval: bool, max_gens: int | None,
            root: Path = C.RUNS, log: Callable[[str], None] = print) -> dict[str, dict]:
    cfg = EVAL_CFG[quick]
    out: dict[str, dict] = {}
    for key in run_list:
        game, run = key.split("/", 1)
        reg = read_registry(game, run, root)
        if reg is None:
            log(f"[e3] {key}: no registry, skipped")
            continue
        rows = tetris_rows(reg) if game == "tetris" else bg_rows(reg)
        plug = reg["_config"].get("plugin", {})
        ent = {"game": game, "run": run, "champion": reg.get("champion"), "n_gens": len(rows),
               "last_gen": rows[-1]["gen"] if rows else None, "teacher": plug.get("teacher"),
               "registry_mtime": reg["_mtime"], "rsl_config": reg["_config"], "registry": rows,
               "reeval": []}
        if reeval and rows:
            ent["reeval"] = reeval_run(game, run, reg, cfg, max_gens, log)
        out[key] = ent
    return out


def _f(v: Any, fmt: str) -> str:
    return "-" if v is None else format(v, fmt)


def summary_lines(runs: Mapping[str, Mapping]) -> list[str]:
    lines = []
    for key, e in runs.items():
        rv = {r["gen"]: r for r in e["reeval"]}
        lines.append(f"{key}: champion gen {e['champion']}, {e['n_gens']} gens")
        if e["game"] == "tetris":
            lines.append("  gen P  gate_mean [ci]        reg_bench  e3_bench [ci]         e3_clean  agree  relab")
            for r in e["registry"]:
                g, v = r.get("gate") or {}, rv.get(r["gen"])
                gs = (f"{g['mean']:+7.2f} [{_f(g.get('ci_low'), '+.1f')},{_f(g.get('ci_high'), '+.1f')}]"
                      if g.get("mean") is not None else " " * 21)
                bc = (v or {}).get("bench_ci") or [None, None]
                es = (f"{v['bench_mean']:6.1f} [{_f(bc[0], '5.1f')},{_f(bc[1], '5.1f')}]  "
                      f"{_f(v.get('clean_mean'), '6.1f')}" if v else " " * 29)
                lines.append(f"  {r['gen']:3d} {'P' if r['promoted'] else '.'}  {gs:<21}  "
                             f"{_f(r['bench_mean'], '8.1f')}   {es:<29}  {_f(r['agree'], '.3f')}  "
                             f"{r.get('relabelled') or 0:5d}")
        else:
            lines.append("  gen P  gate_mean [ci]        wr_rand  wr_heur  e3_wr_heur [ci]        e3_ppg   games")
            for r in e["registry"]:
                g, v = r.get("gate") or {}, rv.get(r["gen"])
                gs = (f"{g['mean']:+7.3f} [{_f(g.get('ci_low'), '+.2f')},{_f(g.get('ci_high'), '+.2f')}]"
                      if g.get("mean") is not None else " " * 21)
                es = (f"{v['win_rate']:.3f} [{v['wr_ci'][0]:.3f},{v['wr_ci'][1]:.3f}]  {v['ppg']:+.3f}"
                      if v else " " * 29)
                lines.append(f"  {r['gen']:3d} {'P' if r['promoted'] else '.'}  {gs:<21}  "
                             f"{_f(r['wr_random'], '.3f')}    {_f(r['wr_heur'], '.3f')}    {es:<29}  "
                             f"{r.get('games_trained') or 0}")
    return lines


def main(argv: Sequence[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    C.add_common_args(ap)
    ap.add_argument("--runs", default=",".join(DEFAULT_RUN_LIST), help="comma list of game/run")
    ap.add_argument("--max-gens", type=int, default=None,
                    help="re-evaluate at most K gens per run (default: all; quick: 4)")
    ap.add_argument("--no-reeval", action="store_true", help="registry curves only")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    t0, m0 = time.perf_counter(), C.machine_info()
    max_gens = a.max_gens if a.max_gens is not None else (4 if a.quick else None)
    runs = collect([r.strip() for r in a.runs.split(",") if r.strip()], a.quick, not a.no_reeval, max_gens)
    figs: list[str] = []
    if not a.no_plot:
        (C.FIGURES / "quick").mkdir(parents=True, exist_ok=True)
        for fn in (plot_tetris, plot_backgammon, plot_gate):
            figs += [str(p.relative_to(C.ROOT)) for p in fn(runs, a.quick)]
    config = {"runs": a.runs, "eval": EVAL_CFG[a.quick], "max_gens": max_gens,
              "reeval": not a.no_reeval,
              "seeds": {"tetris_bench": C.eval_seeds("tetris", 1)[0], "tetris_clean_offset": CLEAN_OFFSET,
                        "backgammon_pairs": C.eval_seeds("backgammon", 1)[0]},
              "engines": "greedy JevTetris / JevBackgammon (make_engine 'jev-gen<k>'), "
                         "backgammon opponent 'heuristic'; turn-based, no clock"}
    path = C.write_results("e3_curves", {"runs": runs, "figures": figs,
                                         "elapsed_s": time.perf_counter() - t0}, a.quick, config, m0)
    print("\n".join(summary_lines(runs)))
    print(f"[e3] wrote {path.relative_to(C.ROOT)}; figures {figs}; {time.perf_counter() - t0:.0f} s; "
          f"load {os.getloadavg()[0]:.0f}")
    return runs


if __name__ == "__main__":
    main()
