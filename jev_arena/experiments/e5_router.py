"""E5 -- deadline-aware System-One / System-Two router and the RSL bandit over tau.

Usage::

    python -m jev_arena.experiments.e5_router [--quick] [--live] [--s2 deep-wide,deep]
        [--board clean|garbage] [--episodes N] [--trace-kind traces|traces_wall|traces_cpu]
        [--plot-only] [--jev-gen K] [--jev-sha SHA]

Router (``rsl/router.RouterEngine``): S1 = Jev champion, S2 = deep-wide / deep
Tetris search. A decision escalates to S2 when Jev's ``action`` confidence < tau
and the time left before lock (minus 6 inputs) exceeds S2's predicted latency.

1. ``sweep``: tau in TAUS x level in LEVELS (clean-board real-time Tetris, same
   seeds and common-random-number latency draws for every cell): lines, escalation
   rate, deadline-skip rate (low confidence but no time for S2), S2-late rate (S2
   sampled latency > time to lock), mean charged latency, ``vs_s1`` = paired
   per-seed difference to tau=0 (pure Jev). ``optimum``: best tau by mean, plus a
   paired t-test against every other tau; ``significant`` is False and
   ``indistinguishable`` lists the taus whose paired CI includes 0 when the best
   is not separable (report "indistinguishable", not "tau* = x").
2. ``bandit``: ``rsl/router.run_bandit`` with ``UCBThresholdBandit(TAUS)`` learns
   tau online per level (reward = episode lines; arm k-th pull plays
   ``seeds[k % len(seeds)]``). Full mode: fresh seeds disjoint from the sweep's
   (``eval_seeds(offset=BANDIT_OFFSET)``), so the learned tau is tested out of
   sample. Quick mode (and ``--bandit-sweep-seeds``): the sweep seeds, whose
   (tau, seed) episodes are then reused verbatim from the sweep (exact in trace
   mode: same trace seed, deterministic engines). The final best arm is compared
   with the sweep optimum (``regret_lines`` = sweep lines at optimum - at learned tau).
   ``compare.verdict``: "smoke-test" when every episode was replayed from the sweep
   (quick mode: not evidence of learning); else "learned" only if the learned arm
   beats every other arm in a paired test over their *shared* seeds, otherwise
   "not-separable" (``ties`` = arms with an equal raw mean).
3. ``confidence``: histogram of Jev's action confidence over the *unique* states
   (seed, piece, board, piece, preview) seen in the sweep -- identical episodes
   across levels / tau arms are counted once (``n``; ``n_decisions`` = raw count).

``--board garbage``: the same on the GarbageBench board (``GarbageSession(realtime=True)``:
6 garbage rows + a rising row every 3 pieces), levels LEVELS_GARBAGE, where engines
separate and high stacks make deadlines tight. Output ``e5_router_garbage[_wall].json``,
figures ``*_garbage``. It also runs the pure-strategy ``baselines`` (BASELINES: jev,
deep-wide, deep as the only engine -- no router, no deadline check, a slow answer just
arrives late) on the same seeds / CRN latency draws, and ``compare``: per S2 and level,
the router at its best tau vs tau=0 (= Jev alone), tau=1.01 and every pure baseline
(paired over seeds).

Latency: trace mode (default) as in E2 (E1 traces, on-the-fly fallback; exact
skip + decision-cache optimisations, see ``e2_realtime``); ``--trace-kind
traces_wall`` = E1's loaded-machine wall times (suffix ``_wall``); ``--live`` =
real wall time.

Jev is pinned for the whole run (``--jev-gen``, ``--jev-sha``; see ``e2_realtime``).

Expected time on the loaded M4 (load ~100): quick ~8-10 min; full ~8-12 h
(dominated by deep-wide escalations at tau >= 0.8). ``--board garbage``: episodes are
shorter (top-outs), see the run report for timings.
"""
from __future__ import annotations

import argparse
import time
from typing import Any, Mapping, Sequence

import numpy as np

from . import common as C
from .e2_realtime import (TRACE_KINDS, EngineBank, add_jev_args, aggregate, ensure_traces, paired_diff,
                          pin_jev, public, run_cell, run_episode, suffix)
from ..rsl.router import UCBThresholdBandit, run_bandit

TAUS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.01)
LEVELS = (0, 13, 19, 29)
LEVELS_GARBAGE = (0, 9, 19, 29)
BOARDS = ("clean", "garbage")
BASELINES = ("jev", "deep-wide", "deep")        # pure strategies (garbage board only)
PLAN = {"full": {"s2": ("deep-wide", "deep"), "seeds": 6, "pieces": 300,
                 "bandit_s2": "deep-wide", "bandit_levels": LEVELS, "episodes": 60, "bandit_pieces": 300,
                 "bandit_fresh": True},
        "quick": {"s2": ("deep",), "seeds": 2, "pieces": 60,
                  "bandit_s2": "deep", "bandit_levels": (13, 29), "episodes": 12, "bandit_pieces": 60,
                  "bandit_fresh": False}}
GARBAGE_BANDIT_LEVELS = {"full": LEVELS_GARBAGE, "quick": (19, 29)}
BANDIT_OFFSET = 10_000


def exp_name(board: str = "clean", live: bool = False, trace_kind: str = "traces") -> str:
    """Results / figure stem: e5_router[_garbage][_wall|_cpu] (clean + default trace = 'e5_router')."""
    return "e5_router" + ("" if board == "clean" else f"_{board}") + ("" if live else suffix(trace_kind))


def router_name(s2: str, tau: float) -> str:
    return f"router:{s2}:{tau:g}"


def _pick(cands: Mapping[float, Mapping[str, Any]]) -> dict[str, Any]:
    """Best tau by mean lines (ties: lower escalation) + paired test vs every other tau.
    ``cands``: tau -> {lines_mean, escalation_rate, per_seed}."""
    bt = max(cands, key=lambda t: (cands[t]["lines_mean"], -cands[t]["escalation_rate"]))
    b = cands[bt]
    tests = {f"{t:g}": paired_diff(b["per_seed"], c["per_seed"]) for t, c in cands.items() if t != bt}
    indist = sorted([bt] + [t for t in cands if t != bt and not tests[f"{t:g}"]["significant"]])
    return {"tau": bt, "lines_mean": b["lines_mean"], "escalation_rate": b["escalation_rate"],
            "significant": len(indist) == 1, "indistinguishable": indist,
            "paired_vs_best": {k: {x: v[x] for x in ("n", "mean", "lo", "hi", "significant")}
                               for k, v in tests.items()}}


def optimum(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per level and overall (per-seed mean over levels): best tau by mean lines
    (ties: lower escalation rate), with paired-over-seeds significance (see _pick)."""
    out: dict[str, Any] = {}
    for lv in sorted({c["level"] for c in cells}):
        out[str(lv)] = _pick({c["tau"]: c for c in cells if c["level"] == lv})
    taus = sorted({c["tau"] for c in cells})
    agg: dict[float, dict[str, Any]] = {}
    for t in taus:
        cs = [c for c in cells if c["tau"] == t]
        seeds = set.intersection(*(set(c["per_seed"]) for c in cs))
        agg[t] = {"lines_mean": float(np.mean([c["lines_mean"] for c in cs])),
                  "escalation_rate": float(np.mean([c["escalation_rate"] for c in cs])),
                  "per_seed": {k: float(np.mean([c["per_seed"][k] for c in cs])) for k in seeds}}
    out["overall"] = _pick(agg)
    return out


def compare_baselines(cells: Sequence[Mapping[str, Any]], base_cells: Sequence[Mapping[str, Any]],
                      opt: Mapping[str, Any]) -> dict[str, Any]:
    """Per S2 and level: the router at its sweep-best tau vs Jev alone (tau=0), the
    always-escalate router (largest tau) and every pure baseline, paired over seeds
    (router - reference). ``beats_all``: every difference significant and > 0."""
    out: dict[str, Any] = {}
    for s2, o in opt.items():
        out[s2] = {}
        for lv in sorted({c["level"] for c in cells if c["s2"] == s2}):
            d = {c["tau"]: c for c in cells if c["s2"] == s2 and c["level"] == lv}
            bt = o[str(lv)]["tau"]
            refs = {"router tau=0 (jev)": d.get(min(d)), f"router tau={max(d):g}": d.get(max(d))}
            refs |= {f"{c['engine']} pure": c for c in base_cells if c["level"] == lv}
            vs = {}
            for k, r in refs.items():
                if r is None or r is d[bt]:
                    continue
                pd = paired_diff(d[bt]["per_seed"], r["per_seed"])
                vs[k] = {x: pd[x] for x in ("n", "mean", "lo", "hi", "significant")} | \
                    {"ref_lines_mean": r["lines_mean"]}
            out[s2][str(lv)] = {"tau": bt, "lines_mean": d[bt]["lines_mean"],
                                "escalation_rate": d[bt]["escalation_rate"], "vs": vs,
                                "beats_all": bool(vs) and all(v["significant"] and v["mean"] > 0
                                                              for v in vs.values())}
    return out


def bandit_verdict(traj: Sequence[Mapping[str, Any]], learned: float, n_memo: int) -> dict[str, Any]:
    """Is the bandit's best arm actually better? Paired tests vs every other arm over
    the seeds both arms played (per-seed mean reward)."""
    per: dict[float, dict[str, list[float]]] = {}
    for t in traj:
        per.setdefault(t["tau"], {}).setdefault(str(t["seed"]), []).append(t["reward"])
    mean = {a: {k: float(np.mean(v)) for k, v in d.items()} for a, d in per.items()}
    raw = {a: float(np.mean([r for v in d.values() for r in v])) for a, d in per.items()}
    tests = {f"{a:g}": paired_diff(mean[learned], mean[a]) for a in mean if a != learned}
    ok = bool(tests) and all(v["significant"] and v["mean"] > 0 for v in tests.values())
    verdict = "smoke-test" if n_memo == len(traj) else ("learned" if ok else "not-separable")
    return {"verdict": verdict, "ties": sorted(a for a in raw if abs(raw[a] - raw[learned]) < 1e-9),
            "paired_vs_learned": {k: {x: v[x] for x in ("n", "mean", "lo", "hi", "significant")}
                                  for k, v in tests.items()}}


class _Arm:
    """Placeholder handed to run_bandit: the real router is built per episode inside play_fn
    (so its trace seed can depend on the game seed); ``escalation_rate`` is filled after play."""

    def __init__(self, tau: float):
        self.tau, self.escalation_rate = tau, float("nan")


def bandit_level(bank: EngineBank, s2: str, level: int, episodes: int, seeds: Sequence[int],
                 pieces: int, seed: int = 0, memo: Mapping[tuple, dict] | None = None,
                 variant: str = "clean") -> dict[str, Any]:
    """Bandit at one level. Episode (tau, game seed) uses the same CRN latency draws as the sweep,
    so in trace mode it is deterministic and, if ``memo`` has it (key: name, seed, level,
    pieces), the sweep's episode is reused verbatim (exact; flagged ``memo=True``)."""
    eps: list[dict[str, Any]] = []
    bandit = UCBThresholdBandit(TAUS, seed=seed + level)

    def play(arm: _Arm, sd: int) -> float:
        name = router_name(s2, arm.tau)
        hit = (memo or {}).get((name, sd, level, pieces))
        ep = {**hit, "memo": True} if hit is not None else \
            run_episode(bank.build(name, sd, seed), sd, level, variant=variant, max_pieces=pieces)
        arm.escalation_rate = ep["escalation_rate"]
        eps.append({"engine": name, **ep})
        return float(ep["lines"])

    traj = run_bandit(_Arm, play, episodes, seeds, bandit)
    for t, e in zip(traj, eps):
        t |= {"pieces": e["pieces"], "deadline_skip_rate": e["deadline_skip_rate"],
              "latency_mean_ms": e["latency"]["mean"]}
    return {"level": level, "s2": s2, "trajectory": traj, "summary": bandit.summary(),
            "state": bandit.state_dict() | {"rng": None}, "episodes": eps}


# ---------------------------------------------------------------- figures

def plot(res: Mapping[str, Any]) -> list[str]:
    """figures/e5_router_sweep, e5_bandit, e5_confidence_hist (png + pdf; +suffix for a
    non-default trace kind)."""
    board = res["config"].get("board", "clean")
    sfx = ("" if board == "clean" else f"_{board}") + suffix(res["config"]["latency"].get("kind", "live"))
    import matplotlib.pyplot as plt
    from ..viz import style as S
    S.apply_style("slide")
    out: list[str] = []
    cells = res["sweep"]["cells"]
    base_cells = (res.get("baselines") or {}).get("cells") or []
    levels = sorted({c["level"] for c in cells})
    s2s = list(dict.fromkeys(c["s2"] for c in cells))

    # 1. frontier: lines vs escalation rate, one panel per level, one line per S2
    fig, axes = plt.subplots(1, len(levels), figsize=(3.4 * len(levels) + 1, 4.4), sharey=True, squeeze=False)
    for ax, lv in zip(axes[0], levels):
        for s2 in s2s:
            cs = sorted((c for c in cells if c["level"] == lv and c["s2"] == s2), key=lambda c: c["tau"])
            x = [c["escalation_rate"] for c in cs]
            y = [c["lines_mean"] for c in cs]
            col = S.color_for(s2)
            ax.plot(x, y, "-o", color=col, label=f"S2 = {S.label_for(s2)}", ms=6, mec="white", mew=1.5)
            pts: dict[tuple, list[str]] = {}            # merge labels of coinciding points
            for c in cs:
                pts.setdefault((round(c["escalation_rate"], 3), round(c["lines_mean"], 3)), []).append(f"{c['tau']:g}")
            for (ex, ly), labs in pts.items():
                ax.annotate(", ".join(labs), (ex, ly), textcoords="offset points", xytext=(5, 6),
                            fontsize=9, color=S.TEXT)
            opt = (res.get("optimum", {}).get(s2) or {}).get(str(lv))
            if opt:
                bc = next(c for c in cs if c["tau"] == opt["tau"])
                ax.plot([bc["escalation_rate"]], [bc["lines_mean"]], "o", ms=13, mfc="none", mec=col, mew=1.8)
        for j, bcell in enumerate(c for c in base_cells if c["level"] == lv):     # pure strategies
            ax.axhline(bcell["lines_mean"], color=S.color_for(bcell["engine"]), lw=1.2,
                       ls=("--", ":", "-.")[j % 3], label=f"{S.label_for(bcell['engine'])} pure")
        ax.set_title(f"Level {lv}", fontsize=13)
        ax.set_xlabel("Escalation rate")
        ax.set_xlim(-0.05, 1.05)
    axes[0][0].set_ylabel("Lines cleared (mean)")
    axes[0][-1].legend(loc="lower right", fontsize=10)
    fig.suptitle("E5  Router frontier" + (f" ({board} board)" if board != "clean" else "")
                 + ": lines vs System-Two call rate (labels = τ, ring = best τ)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    out += map(str, S.savefig(fig, "e5_router_sweep" + sfx))

    # 2. bandit trajectories: chosen tau (top) and reward (bottom) per level
    bl = res.get("bandit") or []
    if bl:
        fig, axes = plt.subplots(2, len(bl), figsize=(4.2 * len(bl) + 1, 6), sharex=True, squeeze=False)
        for j, b in enumerate(bl):
            tr = b["trajectory"]
            ep = [t["episode"] for t in tr]
            ax = axes[0][j]
            ax.step(ep, [t["tau"] for t in tr], where="mid", color=S.lighten(S.NAVY, 0.55), lw=1.2)
            ax.plot(ep, [t["tau"] for t in tr], "o", color=S.NAVY, ms=5)
            opt = (res.get("optimum", {}).get(b["s2"]) or {}).get(str(b["level"]))
            if opt:
                ax.axhline(opt["tau"], color=S.ORANGE, lw=1.5, ls="--")
                ax.text(ep[0], opt["tau"], "sweep best ", color=S.TEXT, va="center", ha="right", fontsize=9)
            v = (b.get("compare") or {}).get("verdict", "")
            ax.set_title(f"Level {b['level']}  (best arm τ = {b['summary']['best_tau']:g}; {v})", fontsize=13)
            ax.set_yticks(TAUS, [f"{t:g}" for t in TAUS])
            ax = axes[1][j]
            r = np.array([t["reward"] for t in tr], float)
            ax.plot(ep, r, "o", color=S.lighten(S.TEAL, 0.35), ms=5, label="episode lines")
            ax.plot(ep, np.cumsum(r) / np.arange(1, len(r) + 1), color=S.TEAL, label="running mean")
            ax.set_xlabel("Episode")
        axes[0][0].set_ylabel("Chosen τ")
        axes[1][0].set_ylabel("Reward (lines)")
        axes[1][-1].legend(loc="lower right", fontsize=10)
        fig.suptitle(f"E5  UCB1 bandit over τ (S2 = {S.label_for(bl[0]['s2'])})", x=0.01, ha="left",
                     fontweight="bold")
        fig.tight_layout()
        out += map(str, S.savefig(fig, "e5_bandit" + sfx))

    # 3. Jev confidence histogram with the tau grid
    ch = res.get("confidence")
    if ch:
        h = np.asarray(ch["hist"], float)
        edges = np.asarray(ch["edges"], float)
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.bar(edges[:-1], h / max(h.sum(), 1), width=np.diff(edges), align="edge", color=S.TEAL,
               edgecolor="white", linewidth=1.0)
        for t in TAUS[1:-1]:
            ax.axvline(t, color=S.GREY, lw=0.9, ls=":")
            ax.text(t, ax.get_ylim()[1] * 0.98, f"τ={t:g}\n{ch['frac_below'][f'{t:g}']:.0%} below",
                    ha="center", va="top", fontsize=9, color=S.TEXT,
                    bbox={"fc": "white", "ec": "none", "pad": 1})
        ax.set_xlabel("Jev action confidence (normalised)")
        ax.set_ylabel("Fraction of decisions")
        ax.set_xlim(0, 1)
        ax.set_title(f"E5  Jev confidence over {ch['n']} unique states "
                     f"({ch.get('n_decisions', ch['n'])} decisions, gen {ch.get('gen')})")
        out += map(str, S.savefig(fig, "e5_confidence_hist" + sfx))
    return out


# ------------------------------------------------------------------- main

def confidence_summary(eps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Histogram of Jev's confidence over unique states (``_conf`` state ids, keyed with
    the game seed); falls back to summed ``conf_hist`` if episodes carry no ids."""
    uniq: dict[int, float] = {}
    for e in eps:
        for k, c in e.get("_conf", ()):
            uniq.setdefault(k, c)
    n_dec = int(sum(sum(e["conf_hist"]) for e in eps))
    if uniq:
        h = np.histogram(list(uniq.values()), bins=50, range=(0.0, 1.0))[0].astype(float)
    else:
        h = np.sum([e["conf_hist"] for e in eps], axis=0).astype(float) if eps else np.zeros(50)
    edges = np.linspace(0.0, 1.0, len(h) + 1)
    tot = max(float(h.sum()), 1.0)
    frac = {f"{t:g}": float(h[edges[:-1] < t - 1e-9].sum() / tot) for t in TAUS}
    centers = (edges[:-1] + edges[1:]) / 2
    return {"hist": h.tolist(), "edges": edges.tolist(), "n": int(h.sum()), "n_decisions": n_dec,
            "n_episodes": len(eps), "dedup": bool(uniq), "frac_below": frac,
            "mean": float((h * centers).sum() / tot), "frac_ge_0.98": float(h[edges[:-1] >= 0.98].sum() / tot)}


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--s2", default=None, help="comma list of System-Two engines for the sweep")
    ap.add_argument("--episodes", type=int, default=None, help="bandit episodes per level")
    ap.add_argument("--bandit-sweep-seeds", action="store_true", help="bandit on the sweep seeds (reuse)")
    ap.add_argument("--no-bandit", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="disable the exact decision cache")
    ap.add_argument("--trace-kind", default="traces", choices=TRACE_KINDS,
                    help="E1 trace key (traces_wall = loaded-machine wall time); non-default -> name suffix")
    ap.add_argument("--board", default="clean", choices=BOARDS,
                    help="clean (default) or garbage = GarbageBench real-time board (+ pure baselines); "
                         "garbage -> name suffix _garbage")
    ap.add_argument("--plot-only", action="store_true")
    add_jev_args(ap)
    a = ap.parse_args(argv)
    garbage = a.board == "garbage"
    exp = exp_name(a.board, a.live, a.trace_kind)
    if a.plot_only:
        res = C.load_results(exp, a.quick)
        print("\n".join(plot(res)))
        return res
    m0 = C.machine_info()
    P = dict(PLAN["quick" if a.quick else "full"])
    levels = LEVELS_GARBAGE if garbage else LEVELS
    if garbage:
        P["bandit_levels"] = GARBAGE_BANDIT_LEVELS["quick" if a.quick else "full"]
    baselines = BASELINES if garbage else ()
    s2s = tuple(a.s2.split(",")) if a.s2 else P["s2"]
    episodes = a.episodes or P["episodes"]
    fresh = P["bandit_fresh"] and not a.bandit_sweep_seeds
    seeds = C.eval_seeds("tetris", P["seeds"])
    b_seeds = C.eval_seeds("tetris", P["seeds"], offset=BANDIT_OFFSET) if fresh else seeds
    need = ["jev"] + sorted((set(s2s) | ({P["bandit_s2"]} if not a.no_bandit else set()) | set(baselines))
                            - {"jev"})
    if a.live:
        traces, tmeta = None, {"mode": "live"}
    else:
        traces, tmeta = ensure_traces(need, a.quick, a.traces, a.run_tetris, a.trace_kind)
        tmeta["mode"] = "trace"
    bank = EngineBank(traces, a.run_tetris, cache=not a.no_cache,
                      jev_gen=pin_jev(a.run_tetris, a.jev_gen), jev_sha=a.jev_sha)
    cfg = {"latency_crn": "sample seeded by (leaf engine, game seed, --seed, piece index)",
           "ci": "Student-t 95%; tau comparisons paired over seeds","taus": TAUS, "levels": levels, "s2": s2s, "plan": P, "seeds": seeds, "bandit_seeds": b_seeds,
           "bandit_fresh_seeds": fresh, "episodes": episodes, "seed": a.seed, "latency": tmeta,
           "decision_cache": bank.cache, "skip_optimisation": not a.live, "questions": ["action"],
           "router": {"deadline": "tetris_deadline (time_to_lock - 6 inputs)", "safety_ms": 5.0,
                      "s2_latency_model": "LatencyModel() defaults"}}
    if garbage:
        cfg |= {"board": "garbage", "session": "GarbageSession(seed, realtime=True, level, max_pieces)",
                "baselines": list(baselines),
                "baseline_note": "pure engine, no router / deadline check; a late answer is applied late "
                                 "or the piece locks first (same CRN latency draws as the routers' leaves)"}
    res: dict[str, Any] = {"engines": {n: bank.info(n) for n in need}, "sweep": {"cells": []},
                           "episodes": [], "bandit": []}
    t0 = time.perf_counter()
    memo: dict[tuple, dict] = {}
    sweep_eps: list[dict] = []

    def save() -> None:
        res["cache"], res["elapsed_s"] = bank.cache_stats(), time.perf_counter() - t0
        res["jev_pin"] = bank.jev_pin()
        C.write_results(exp, res, a.quick, cfg, m0)

    for s2 in s2s:
        for lv in levels:
            for tau in TAUS:
                name = router_name(s2, tau)
                t = time.perf_counter()
                eps = run_cell(bank, name, lv, seeds, P["pieces"], a.board, a.seed)
                for e in eps:
                    memo[(name, e["seed"], lv, P["pieces"])] = e
                row = {"engine": name, "s2": s2, "tau": tau, "level": lv, **aggregate(eps)}
                if tau != TAUS[0]:
                    s1 = next(c for c in res["sweep"]["cells"] if c["s2"] == s2 and c["level"] == lv
                              and c["tau"] == TAUS[0])
                    row["vs_s1"] = {k: v for k, v in paired_diff(row["per_seed"], s1["per_seed"]).items()}
                res["sweep"]["cells"].append(row)
                sweep_eps += eps
                res["episodes"] += map(public, eps)
                print(f"[sweep] {s2:9s} L{lv:<2d} tau {tau:4.2f} lines {row['lines_mean']:6.1f} "
                      f"esc {row['escalation_rate']:.2f} dl-skip {row['deadline_skip_rate']:.2f} "
                      f"lat {row['latency_mean_ms']:6.1f} ms ({time.perf_counter() - t:5.1f}s)", flush=True)
            save()
    if baselines:
        res["baselines"] = {"cells": []}
        for name in baselines:
            for lv in levels:
                t = time.perf_counter()
                eps = run_cell(bank, name, lv, seeds, P["pieces"], a.board, a.seed)
                row = {"engine": name, "level": lv, **aggregate(eps)}
                res["baselines"]["cells"].append(row)
                res["episodes"] += [{**public(e), "part": "baseline"} for e in eps]
                print(f"[base ] {name:9s} L{lv:<2d} pure     lines {row['lines_mean']:6.1f} "
                      f"skip {row['skipped_call_frac']:.2f} lat {row['latency_mean_ms']:6.1f} ms "
                      f"({time.perf_counter() - t:5.1f}s)", flush=True)
            save()
    res["optimum"] = {s2: optimum([c for c in res["sweep"]["cells"] if c["s2"] == s2]) for s2 in s2s}
    if baselines:
        res["compare"] = compare_baselines(res["sweep"]["cells"], res["baselines"]["cells"], res["optimum"])
    res["confidence"] = confidence_summary(sweep_eps) | {"gen": res["engines"]["jev"].get("gen")}
    save()
    if not a.no_bandit:
        s2 = P["bandit_s2"]
        for lv in P["bandit_levels"]:
            t = time.perf_counter()
            b = bandit_level(bank, s2, lv, episodes, b_seeds, P["bandit_pieces"], a.seed,
                             memo if (not a.live and P["bandit_pieces"] == P["pieces"]) else None,
                             variant=a.board)
            learned = b["summary"]["best_tau"]
            opt = res["optimum"].get(s2, {}).get(str(lv))
            sw = {c["tau"]: c["lines_mean"] for c in res["sweep"]["cells"] if c["s2"] == s2 and c["level"] == lv}
            b["compare"] = {"learned_tau": learned, "sweep_best_tau": opt["tau"] if opt else None,
                            "regret_lines": (opt["lines_mean"] - sw[learned]) if opt and learned in sw else None,
                            "n_memo": sum(bool(e.get("memo")) for e in b["episodes"])}
            b["compare"] |= bandit_verdict(b["trajectory"], learned, b["compare"]["n_memo"])
            res["episodes"] += [{**public(e), "part": "bandit"} for e in b.pop("episodes")]
            res["bandit"].append(b)
            print(f"[bandit] {s2} L{lv:<2d} best arm {learned:g} [{b['compare']['verdict']}] (sweep best "
                  f"{b['compare']['sweep_best_tau']}) regret {b['compare']['regret_lines']} "
                  f"({time.perf_counter() - t:5.1f}s)", flush=True)
            save()
    save()
    if res["jev_pin"]["champion_changed"]:
        import warnings
        warnings.warn(f"Jev champion moved during the run (used gen {res['jev_pin']['gen']}, "
                      f"now {res['jev_pin']['champion_at_end']}); results describe the pinned gen")
    figs = plot(C.load_results(exp, a.quick))
    print_summary(res, C.results_path(exp, a.quick), figs, board=a.board)
    return res


def print_summary(res: Mapping[str, Any], path: Any, figs: Sequence[str], board: str | None = None) -> None:
    cells = res["sweep"]["cells"]
    board = board or (res.get("config") or {}).get("board", "clean")
    print(f"\nE5 router sweep{'' if board == 'clean' else f' ({board} board)'} -> {path}")
    for s2 in dict.fromkeys(c["s2"] for c in cells):
        print(f"S2={s2}: lines / escalation rate per level x tau")
        print(f"{'level':>6s}" + "".join(f"{'t=' + format(t, 'g'):>13s}" for t in TAUS))
        for lv in sorted({c["level"] for c in cells}):
            d = {c["tau"]: c for c in cells if c["s2"] == s2 and c["level"] == lv}
            print(f"{lv:6d}" + "".join(f"{d[t]['lines_mean']:7.1f}/{d[t]['escalation_rate']:.2f}" if t in d
                                       else f"{'-':>13s}" for t in TAUS))
        for lv, o in res["optimum"][s2].items():
            print(f"  optimum L{lv}: tau {o['tau']:g} lines {o['lines_mean']:.1f} "
                  + ("(significant)" if o["significant"] else
                     f"(not separable; indistinguishable set {[f'{t:g}' for t in o['indistinguishable']]})"))
    bcells = (res.get("baselines") or {}).get("cells") or []
    if bcells:
        lvs = sorted({c["level"] for c in bcells})
        print("pure baselines (no router): lines per level")
        print(f"{'engine':>10s}" + "".join(f"{'L' + str(l):>9s}" for l in lvs))
        for e in dict.fromkeys(c["engine"] for c in bcells):
            d = {c["level"]: c["lines_mean"] for c in bcells if c["engine"] == e}
            print(f"{e:>10s}" + "".join(f"{d[l]:9.1f}" if l in d else f"{'-':>9s}" for l in lvs))
    for s2, per in (res.get("compare") or {}).items():
        for lv, o in per.items():
            print(f"  S2={s2} L{lv}: best tau {o['tau']:g} ({o['lines_mean']:.1f} lines) vs "
                  + ", ".join(f"{k} {v['ref_lines_mean']:.1f} (d={v['mean']:+.1f}{'*' if v['significant'] else ''})"
                              for k, v in o["vs"].items())
                  + ("  [beats all]" if o["beats_all"] else ""))
    c = res["confidence"]
    print(f"Jev confidence: n={c['n']} unique states ({c['n_decisions']} decisions) mean={c['mean']:.3f} frac>=0.98={c['frac_ge_0.98']:.2f} "
          f"frac_below={ {k: round(v, 2) for k, v in c['frac_below'].items()} }")
    for b in res["bandit"]:
        bc = {k: v for k, v in b["compare"].items() if k != "paired_vs_learned"}
        print(f"bandit L{b['level']}: {bc}; arms "
              + ", ".join(f"{x['tau']:g}:{x['n']}" for x in b["summary"]["arms"]))
    jp = res.get("jev_pin") or {}
    print(f"jev gen {jp.get('gen')} sha {str(jp.get('sha256'))[:12]} (champion now {jp.get('champion_at_end')})")
    print(f"cache {res.get('cache')}; elapsed {res.get('elapsed_s', 0):.0f}s; figures {len(figs)} files")


if __name__ == "__main__":
    main()
