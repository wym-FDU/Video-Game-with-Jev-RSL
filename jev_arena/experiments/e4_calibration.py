"""E4: calibration of Jev's typed answers (Choice / Noul / Score) across RSL generations.

Generations compared per game: gen 0, a "mid" promoted generation (the promoted gen
closest to the middle of the champion lineage) and the current champion (read at
run time; gen + sha256 recorded). ``--gens 0,3,7`` overrides the choice.

Run choice (``--run-tetris`` / ``--run-backgammon`` override): among the default runs
with a champion, the one with the longest promoted lineage (recorded as ``run_reason``).

Tetris (default main-search2 / main-deep by the rule above). Greedy Jev
plays ``garbage_n`` GarbageBench episodes and ``clean_n`` clean turn-based
episodes (``clean_pieces``) on E4 seeds (``eval_seeds('tetris', n, offset=10_000)``).
At every decision Jev answers ``action`` (Choice), ``danger`` (Noul) and ``health``
(Score); then:

* Choice: on a seeded Bernoulli(``teacher_frac``) subset of decisions (one draw per
  decision, no budget, hence a uniform sample) the deep teacher (``make_engine('tetris', 'deep')``, beams 8/6,
  bag-aware) answers the same state; agreement = same argmax. Reliability of
  max-probability and of the normalised ``confidence`` vs agreement, ECE.
* danger: label = topped out within the next 30 pieces (``tetris_rsl.outcome_labels``,
  censored decisions dropped) -> Brier, ECE, AUC, reliability.
* health: expected level index (``ScoreAnswer.score``) vs the realised outcome level
  (``outcome_labels`` health: critical / poor = top-out within 10 / 30 pieces, else
  lines in the next 30) and vs lines in the next 30 pieces -> Spearman rho.

Backgammon (run ``--run-backgammon``, default main). Greedy Jev vs the Heuristic on
dice-matched pairs (colours swapped, E4 seeds ``offset=10_000``), turn-based:

* Noul ``win`` (P(mover wins | chosen afterstate)) vs the actual result
  (turn-limit games dropped) -> Brier, ECE, AUC, reliability.
* Choice max-probability vs agreement with Jev-2ply (``jev_search``) built from the
  CURRENT CHAMPION's net (``--bg-ref champion``, a fixed reference across
  generations) or from the same generation (``--bg-ref self``), unlimited budget
  (no clock, so its depth does not depend on machine load), on a seeded subset.

All engines are deterministic (greedy); latency plays no role (turn-based), so the
machine load only affects run time. ECE = equal-width 10-bin expected calibration
error (same formula as the RSL benchmark).

Statistics: outcome labels are shared by all decisions of an episode (Tetris) or of a
game, so decisions are not independent. Every CI (reliability bins, Brier / ECE / AUC,
agreement, health by level) is a percentile cluster bootstrap (B = 2000) over
episodes (Tetris) or dice-matched game pairs (Backgammon); ``n`` (decisions) is
reported next to ``n_clusters`` / ``n_episodes`` / ``n_pairs``.

CLI::

    python -m jev_arena.experiments.e4_calibration [--quick] [--gens 0,3,7]
        [--run-tetris R] [--run-backgammon R] [--bg-ref champion|self] [--skip-tetris|--skip-backgammon]

Expected time (loaded M4): quick ~5-8 min; full ~45-60 min (dominated by
~1500 deep-teacher calls (~0.3 s each under load) per Tetris generation and
~800 Jev-2ply calls per Backgammon generation).
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import common as C

SEED_OFFSET = 10_000
# Teacher / reference subsets: an independent Bernoulli(frac) draw per decision, no
# budget, so the subset is a uniform random sample of all decisions (fracs chosen so
# that the expected count is ~1000 / ~700 (full) and ~80 / ~55 (quick)).
CFG = {
    False: {"garbage_n": 48, "clean_n": 8, "clean_pieces": 500, "teacher_frac": 0.08,
            "bg_pairs": 200, "ref_frac": 0.08},
    True: {"garbage_n": 6, "clean_n": 2, "clean_pieces": 200, "teacher_frac": 0.1,
           "bg_pairs": 25, "ref_frac": 0.05},
}
BINS = 10


# ----------------------------------------------------------------- metrics

def rankdata(a: Sequence[float]) -> np.ndarray:
    """Ranks 1..n with ties averaged."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[order] = np.arange(1, len(a) + 1)
    vals, inv = np.unique(a, return_inverse=True)
    sums = np.bincount(inv, weights=r)
    cnt = np.bincount(inv)
    return (sums / cnt)[inv]


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(p: Sequence[float], y: Sequence[float]) -> float | None:
    """ROC AUC (Mann-Whitney, ties averaged); None if only one class."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(p: Sequence[float], y: Sequence[float], bins: int = BINS) -> float | None:
    """Equal-width ECE (identical to tetris_rsl.ece / backgammon_rsl.calibration)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if p.size == 0:
        return None
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).sum()
                     for k in range(bins) if (b == k).any()) / p.size)


BOOT_B = 2000          # cluster-bootstrap replicates
BOOT_SEED = 4


def _clusters(cid: Sequence[Any] | None, n: int) -> np.ndarray:
    """Cluster index 0..K-1 per decision (None -> every decision its own cluster)."""
    if cid is None:
        return np.arange(n)
    return np.unique(np.asarray(cid), return_inverse=True)[1].reshape(-1)


def boot_weights(k: int, b: int = BOOT_B, seed: int = BOOT_SEED) -> np.ndarray:
    """(b, k) cluster multiplicities of a nonparametric cluster bootstrap (resample the k
    clusters with replacement)."""
    return np.random.default_rng(seed).multinomial(k, np.full(k, 1.0 / k), size=b).astype(float)


def ratio_ci(w: np.ndarray, num: np.ndarray, den: np.ndarray, alpha: float = 0.05) -> list[float] | None:
    """Percentile CI of sum(num)/sum(den) under bootstrap weights ``w`` (b, k); ``num`` /
    ``den`` are per-cluster totals (k,) or (k, m) -> CI per column. Replicates with
    den == 0 are dropped; None if fewer than 20 % remain."""
    nu, de = w @ num, w @ den
    if nu.ndim == 1:
        ok = de > 0
        if ok.mean() < 0.2:
            return None
        r = nu[ok] / de[ok]
        return [float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))]
    return [ratio_ci(w, num[:, j], den[:, j], alpha) for j in range(num.shape[1])]


def _wauc(inv: np.ndarray, m: int, pos: np.ndarray, neg: np.ndarray, wd: np.ndarray) -> float | None:
    """Weighted Mann-Whitney AUC (ties count 1/2); ``inv`` = index of each decision's p
    among the ``m`` sorted unique values, ``pos`` / ``neg`` = label masks, ``wd`` = weights."""
    w1 = np.bincount(inv, weights=wd * pos, minlength=m)
    w0 = np.bincount(inv, weights=wd * neg, minlength=m)
    s1, s0 = w1.sum(), w0.sum()
    if s1 == 0 or s0 == 0:
        return None
    below = np.cumsum(w0) - w0
    return float((w1 * (below + 0.5 * w0)).sum() / (s1 * s0))


def calib(p: Sequence[float], y: Sequence[float], cid: Sequence[Any] | None = None,
          bins: int = BINS, b: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """n, n_clusters, base rate, mean p, Brier, ECE, AUC and reliability bins.

    Labels are per episode / game, so decisions are NOT independent: all CIs (``*_ci`` and
    the per-bin ``ci``) come from a cluster bootstrap over ``cid`` (episode / game-pair
    ids; None = independent decisions), percentile 95 %."""
    p_, y_ = np.asarray(p, float), np.asarray(y, float)
    if p_.size == 0:
        return {"n": 0, "n_clusters": 0, "base_rate": None, "mean_p": None, "brier": None,
                "brier_ci": None, "ece": None, "ece_ci": None, "auc": None, "auc_ci": None,
                "bins": [], "ci_method": None}
    c = _clusters(cid, p_.size)
    k = int(c.max()) + 1
    bi = np.minimum((p_ * bins).astype(int), bins - 1)
    per = lambda v: np.bincount(c, weights=v, minlength=k)                       # (k,)
    grid = lambda v: np.stack([per(v * (bi == j)) for j in range(bins)], 1)       # (k, bins)
    N, H, P = grid(np.ones_like(p_)), grid(y_), grid(p_)
    w = boot_weights(k, b, seed)
    nb, hb, pb = w @ N, w @ H, w @ P
    tot = nb.sum(1)
    ece_b = np.abs(pb - hb).sum(1) / tot
    cnt = per(np.ones_like(p_))
    u, inv = np.unique(p_, return_inverse=True)
    pos, neg = (y_ == 1).astype(float), (y_ == 0).astype(float)
    auc_b = [a for a in (_wauc(inv.reshape(-1), len(u), pos, neg, wr[c]) for wr in w) if a is not None]
    q = lambda r: [float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))]
    bin_ci = ratio_ci(w, H, N)
    nclu = (N > 0).sum(0)
    out_bins = []
    for j in range(bins):
        m = bi == j
        if m.any():
            out_bins.append({"lo": j / bins, "hi": (j + 1) / bins, "n": int(m.sum()),
                             "n_clusters": int(nclu[j]), "mean_p": float(p_[m].mean()),
                             "freq": float(y_[m].mean()), "ci": bin_ci[j]})
    return {"n": int(p_.size), "n_clusters": k, "base_rate": float(y_.mean()), "mean_p": float(p_.mean()),
            "brier": float(((p_ - y_) ** 2).mean()), "brier_ci": ratio_ci(w, per((p_ - y_) ** 2), cnt),
            "ece": ece(p_, y_, bins), "ece_ci": q(ece_b),
            "auc": auc(p_, y_), "auc_ci": q(auc_b) if len(auc_b) >= 0.2 * b else None,
            "bins": out_bins, "ci_method": f"cluster bootstrap over {k} clusters, B={b}, percentile 95 %"}


def cluster_mean_ci(x: Sequence[float], cid: Sequence[Any], b: int = BOOT_B,
                    seed: int = BOOT_SEED) -> list[float] | None:
    """Cluster-bootstrap 95 % CI of a decision-level mean (None if < 2 clusters)."""
    x = np.asarray(x, float)
    if x.size == 0:
        return None
    c = _clusters(cid, x.size)
    k = int(c.max()) + 1
    if k < 2:
        return None
    return ratio_ci(boot_weights(k, b, seed), np.bincount(c, weights=x, minlength=k),
                    np.bincount(c, minlength=k).astype(float))


# ------------------------------------------------------------- generations

def pick_gens(reg: Mapping[str, Any], override: Sequence[int] | None = None) -> dict[str, int]:
    """{'gen0': g, 'mid': g, 'final': champion}; duplicates removed (mid omitted if none)."""
    gens = [e["gen"] for e in reg.get("generations", [])]
    champ = reg.get("champion")
    if override:
        bad = [g for g in override if g not in gens]
        if bad:
            raise LookupError(f"generations {bad} not in registry (have {gens})")
        return {f"gen{g}": g for g in override}
    out = {"gen0": gens[0]}
    lineage = [e["gen"] for e in reg["generations"] if e.get("promoted") and gens[0] < e["gen"] < champ]
    if lineage:
        mid = (gens[0] + champ) / 2
        out["mid"] = min(lineage, key=lambda g: (abs(g - mid), g))
    if champ is not None and champ != gens[0]:
        out["final"] = champ
    return out


# ------------------------------------------------------------------ tetris

def tetris_episode(jev: Any, teacher: Any, session: Any, rng: np.random.Generator,
                   frac: float) -> dict:
    """Play one episode with Jev; per-decision answers + teacher choices on a Bernoulli(frac)
    subset (one uniform draw per decision, independent of state and position)."""
    from ..games.tetris import tetris_questions
    from ..rsl.tetris_rsl import outcome_labels
    s = session
    rec: dict[str, list] = {k: [] for k in ("maxprob", "conf", "danger", "health", "agree")}
    lines: list[float] = []
    while not s.done:
        obs = s.observation()
        qs = tetris_questions(obs)
        obs["_session"] = s
        res = jev.decide(obs, qs)
        a = res.answers["action"]
        rec["maxprob"].append(max(a.probabilities.values()) if a.probabilities else 0.0)
        rec["conf"].append(float(a.confidence))
        rec["danger"].append(float(res.answers["danger"].noul))
        rec["health"].append(float(res.answers["health"].score))
        ag = None
        if rng.random() < frac and len(a.probabilities) > 1:
            t = teacher.decide(obs, {"action": qs["action"]})
            ag = float(t.choice("action") == a.choice)
        rec["agree"].append(ag)
        before = s.lines
        s.step(a.choice, 0.0)
        lines.append(float(s.lines - before))
    n = len(lines)
    danger_y, health_y = outcome_labels(n, s.topped_out, np.asarray(lines))
    cs = np.concatenate([[0.0], np.cumsum(lines)])
    t = np.arange(n)
    l30 = cs[np.minimum(t + 30, n)] - cs[t]
    known30 = (n - t > 30) | s.topped_out
    return {**rec, "danger_y": danger_y.tolist(), "health_y": health_y.tolist(),
            "lines30": l30.tolist(), "lines30_known": known30.tolist(), "lines": s.lines,
            "pieces": s.pieces, "topped_out": bool(s.topped_out)}


def tetris_eval(jev: Any, teacher: Any, cfg: Mapping[str, Any], gen: int) -> dict:
    from ..games.tetris import TetrisSession
    from ..rsl.tetris_rsl import GarbageSession
    gseeds = C.eval_seeds("tetris", cfg["garbage_n"], offset=SEED_OFFSET)
    cseeds = C.eval_seeds("tetris", cfg["clean_n"], offset=SEED_OFFSET + 1_000)
    eps = []
    for kind, seeds in (("garbage", gseeds), ("clean", cseeds)):
        for sd in seeds:
            sess = (GarbageSession(sd) if kind == "garbage" else
                    TetrisSession(sd, realtime=False, max_pieces=cfg["clean_pieces"]))
            eps.append({"kind": kind, "seed": sd,
                        **tetris_episode(jev, teacher, sess, np.random.default_rng([sd, 4]),
                                         cfg["teacher_frac"])})
    cat = lambda k: [x for e in eps for x in e[k]]
    mp, cf, ag = cat("maxprob"), cat("conf"), cat("agree")
    ep = np.array([i for i, e in enumerate(eps) for _ in e["maxprob"]])     # cluster = episode
    m = [i for i, a in enumerate(ag) if a is not None]
    dp, dy = np.array(cat("danger")), np.array(cat("danger_y"))
    hp, hy = np.array(cat("health")), np.array(cat("health_y"))
    l30, k30 = np.array(cat("lines30")), np.array(cat("lines30_known"), bool)
    dk, hk = dy >= 0, hy >= 0
    agree, em = [ag[i] for i in m], ep[m]

    def level(lv: int) -> dict:
        k = hy == lv
        return {"level": lv, "n": int(k.sum()), "n_episodes": int(len(np.unique(ep[k]))),
                "mean_score": float(hp[k].mean()) if k.any() else None,
                "ci": cluster_mean_ci(hp[k], ep[k]) if k.any() else None}

    return {
        "seeds": {"garbage": gseeds, "clean": cseeds},
        "episodes": [{k: e[k] for k in ("kind", "seed", "lines", "pieces", "topped_out")} for e in eps],
        "decisions": len(mp), "n_episodes": len(eps),
        "choice": {"n_teacher": len(m), "n_episodes": int(len(np.unique(em))),
                   "agree": float(np.mean(agree)) if m else None,
                   "agree_ci": cluster_mean_ci(agree, em) if m else None,
                   "mean_maxprob": float(np.mean([mp[i] for i in m])) if m else None,
                   "maxprob": calib([mp[i] for i in m], agree, em),
                   "confidence": calib([cf[i] for i in m], agree, em)},
        "danger": calib(dp[dk], dy[dk], ep[dk]) | {"censored": int((~dk).sum())},
        "health": {"n": int(hk.sum()), "spearman_level": spearman(hp[hk], hy[hk]),
                   "spearman_lines30": spearman(hp[k30], l30[k30]),
                   "by_level": [level(lv) for lv in range(5)]},
    }


# -------------------------------------------------------------- backgammon

class BGRecorder:
    """Wraps a Jev engine; records win Noul, Choice max-prob and reference agreement on a
    Bernoulli(frac) subset of decisions (one uniform draw per decision, no budget)."""

    def __init__(self, engine: Any, ref: Any, frac: float, seed: int):
        self.engine, self.ref, self.name = engine, ref, engine.name
        self.frac, self.rng = frac, np.random.default_rng([seed, 4])
        self.game: list[tuple[int, float, float, float | None]] = []

    def decide(self, state: dict, questions: Mapping[str, Any]):
        res = self.engine.decide(state, questions)
        a = res.answers["action"]
        ag = None
        if self.rng.random() < self.frac and self.ref is not None and len(a.probabilities) > 1:
            ag = float(self.ref.decide(state, {"action": questions["action"]}).choice("action") == a.choice)
        self.game.append((int(state["to_move"]), float(res.answers["win"].noul),
                          max(a.probabilities.values()) if a.probabilities else 1.0, ag))
        return res


def bg_eval(jev: Any, ref: Any, cfg: Mapping[str, Any]) -> dict:
    from ..games.backgammon import play_game
    opp = C.make_engine("backgammon", "heuristic")
    seeds = C.eval_seeds("backgammon", cfg["bg_pairs"], offset=SEED_OFFSET)
    rec = BGRecorder(jev, ref, cfg["ref_frac"], seeds[0])
    wp, wy, wc, mp, ag, ac = [], [], [], [], [], []       # *c = cluster id (dice-matched pair)
    games, unfinished, jev_wins = 0, 0, 0
    for s in seeds:
        for col in (0, 1):
            rec.game = []
            r = play_game((rec, opp) if col == 0 else (opp, rec), s, ask_heads=True, move_time_ms=None)
            games += 1
            jev_wins += r["winner"] == col
            for pl, w, m, a in rec.game:
                if a is not None:
                    mp.append(m)
                    ag.append(a)
                    ac.append(s)
            if r["winner"] is None:
                unfinished += 1
                continue
            wp += [w for _, w, _, _ in rec.game]
            wy += [float(pl == r["winner"]) for pl, _, _, _ in rec.game]
            wc += [s] * len(rec.game)
    return {"seeds": seeds, "games": games, "unfinished": unfinished, "n_pairs": len(seeds),
            "jev_win_rate": jev_wins / max(1, games), "decisions": len(wp),
            "cluster": "dice-matched pair (both colours share the dice)",
            "win": calib(wp, wy, wc),
            "choice": {"n_ref": len(ag), "n_pairs": len(set(ac)), "agree": float(np.mean(ag)) if ag else None,
                       "agree_ci": cluster_mean_ci(ag, ac) if ag else None,
                       "mean_maxprob": float(np.mean(mp)) if mp else None, "maxprob": calib(mp, ag, ac)}}
# ------------------------------------------------------------------ figure

def _rel_panel(ax: Any, series: Sequence[tuple[str, str, Mapping]], title: str, xlabel: str,
               ylabel: str, min_n: int = 5, unit: str = "ep") -> None:
    """Reliability diagram: one line per generation (bins with n >= min_n), cluster-bootstrap
    95 % bars; legend n = decisions / clusters."""
    ax.plot([0, 1], [0, 1], color="#7F7F7F", lw=1, ls="--", zorder=1)
    for label, color, cal in series:
        bins = [b for b in cal.get("bins", []) if b["n"] >= min_n]
        if not bins:
            continue
        e = cal.get("ece")
        nc = cal.get("n_clusters")
        lab = (f"{label} (ECE {e:.3f}, n={cal['n']}" + (f"/{nc} {unit}" if nc else "") + ")"
               if e is not None else label)
        x, y = [b["mean_p"] for b in bins], [b["freq"] for b in bins]
        ax.plot(x, y, color=color, marker="o", ms=6, label=lab, zorder=3)
        for b in bins:
            if b.get("ci"):
                ax.plot([b["mean_p"]] * 2, b["ci"], color=color, lw=1.2, alpha=0.6, zorder=2)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.04), xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, fontsize=13)
    ax.legend(loc="upper left", fontsize=10)


def plot_reliability(res: Mapping[str, Any], quick: bool) -> list:
    import matplotlib.pyplot as plt
    from ..viz.style import apply_style, ramp, savefig
    apply_style("slide")
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
    t, b = res.get("tetris", {}).get("models", {}), res.get("backgammon", {}).get("models", {})

    roles = list(dict.fromkeys([*t, *b]))
    rc = dict(zip(roles, ramp(max(2, len(roles)))[-len(roles):])) if roles else {}

    def ser(models: Mapping, path: Sequence[str]) -> list:
        out = []
        for k, m in models.items():
            c = rc[k]
            d = m
            for p in path:
                d = d.get(p, {}) if isinstance(d, Mapping) else {}
            out.append((f"gen {m['model']['gen']}", c, d))
        return out

    _rel_panel(axs[0, 0], ser(t, ("choice", "maxprob")), "Tetris Choice vs deep teacher",
               "Jev max-probability", "agreement with deep search")
    _rel_panel(axs[0, 1], ser(t, ("danger",)), "Tetris Noul 'danger' (top-out ≤ 30 pieces)",
               "predicted P(top-out)", "observed frequency")
    ax = axs[0, 2]
    for i, (k, m) in enumerate(t.items()):
        c = rc[k]
        h = m["health"]
        lv = [x for x in h["by_level"] if x["mean_score"] is not None]
        dx = 0.08 * (i - (len(t) - 1) / 2)
        rho = h.get("spearman_level")
        ax.plot([x["level"] + dx for x in lv], [x["mean_score"] for x in lv], color=c, marker="o", ms=6,
                label=f"gen {m['model']['gen']} (ρ={rho:.2f})" if rho is not None else f"gen {m['model']['gen']}")
        for x in lv:
            if x["ci"]:
                ax.plot([x["level"] + dx] * 2, x["ci"], color=c, lw=1.2, alpha=0.6)
    from ..games.tetris import HEALTH_LEVELS
    ax.plot([0, 4], [0, 4], color="#7F7F7F", lw=1, ls="--", zorder=1)
    ax.set_xticks(range(5), HEALTH_LEVELS, fontsize=10)
    ax.set_yticks(range(5), HEALTH_LEVELS, fontsize=10)
    ax.set(xlim=(-0.4, 4.4), ylim=(-0.2, 4.2), xlabel="realised outcome level",
           ylabel="mean predicted health score")
    ax.set_title("Tetris Score 'health' vs realised outcome", fontsize=13)
    ax.legend(loc="upper left", fontsize=10)
    _rel_panel(axs[1, 0], ser(b, ("win",)), "Backgammon Noul 'win' vs result",
               "predicted P(win)", "observed win frequency", unit="pairs")
    ref = res.get("backgammon", {}).get("reference", {}).get("label", "Jev-2ply")
    _rel_panel(axs[1, 1], ser(b, ("choice", "maxprob")), f"Backgammon Choice vs {ref}",
               "Jev max-probability", "agreement with Jev-2ply", unit="pairs")
    ax = axs[1, 2]
    heads = [("Tetris\nChoice", t, ("choice", "maxprob")), ("Tetris\ndanger", t, ("danger",)),
             ("BG\nwin", b, ("win",)), ("BG\nChoice", b, ("choice", "maxprob"))]
    n = max(len(roles), 1)
    w = 0.8 / n
    names = {"gen0": "gen 0", "mid": "mid gen", "final": "final (champion)"}
    for j, role in enumerate(roles):
        xs, ys, gl = [], [], []
        for i, (_, models, path) in enumerate(heads):
            if role in models:
                d = models[role]
                for p in path:
                    d = d.get(p, {})
                if d.get("ece") is not None:
                    xs.append(i + (j - (n - 1) / 2) * w)
                    ys.append(d["ece"])
                    gl.append(models[role]["model"]["gen"])
        ax.bar(xs, ys, width=w * 0.9, color=rc[role], label=names.get(role, role))
        for x, y, g in zip(xs, ys, gl):
            ax.text(x, y, f"g{g}", ha="center", va="bottom", fontsize=9, color="#404040")
    ax.set_xticks(range(len(heads)), [h[0] for h in heads], fontsize=11)
    ax.set(ylabel="ECE (10 bins)", ylim=(0, None))
    ax.set_title("Expected calibration error", fontsize=13)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    return savefig(fig, ("quick/" if quick else "") + "e4_reliability")


# -------------------------------------------------------------------- main

def _fmt(v: float | None) -> str:
    return "None" if v is None else f"{v:.3f}"


def _model_info(game: str, run: str, g: int) -> tuple[Any, dict]:
    eng = C.make_engine(game, f"jev-gen{g}", run=run)
    return eng, C.engine_info(eng)


def lineage_len(reg: Mapping[str, Any]) -> int:
    """Number of promoted generations up to (and including) the champion."""
    champ = reg.get("champion")
    if champ is None:
        return 0
    return sum(1 for e in reg.get("generations", []) if e.get("promoted") and e["gen"] <= champ)


def select_run(game: str, run: str | None, root: Any = C.RUNS) -> tuple[str, dict, str]:
    """(run, registry, reason). Explicit ``run`` if given; else, among DEFAULT_RUNS[game]
    with a champion, the one with the longest promoted lineage (so gen 0 / mid / final
    exist where possible; ties -> DEFAULT_RUNS order); else common.resolve_run.
    Raises LookupError for a missing registry."""
    from pathlib import Path
    if run is None:
        cands = [(r, reg) for r in C.DEFAULT_RUNS[game]
                 if (reg := C._registry(game, r, Path(root))) and reg.get("champion") is not None]
        if cands:
            r, reg = max(cands, key=lambda c: lineage_len(c[1]))   # max keeps the first on ties
            lens = {c[0]: lineage_len(c[1]) for c in cands}
            return r, reg, f"longest promoted lineage among {lens}"
        run, reason = C.resolve_run(game, None, root), "common.resolve_run fallback"
    else:
        reason = "explicit"
    reg = C._registry(game, run, Path(root))
    if reg is None:
        raise LookupError(f"no registry for {game} run {run!r} under {root}")
    return run, reg, reason


def run_tetris(sel: tuple[str, dict, str], cfg: Mapping, gens: Sequence[int] | None, log: Callable) -> dict:
    run, reg, reason = sel
    picks = pick_gens(reg, gens)
    teacher = C.make_engine("tetris", "deep")
    out: dict[str, Any] = {"run": run, "run_reason": reason, "champion": reg["champion"], "picks": picks,
                           "teacher": C.engine_info(teacher), "models": {}}
    for role, g in picks.items():
        t0 = time.perf_counter()
        eng, info = _model_info("tetris", run, g)
        r = tetris_eval(eng, teacher, cfg, g)
        r |= {"model": info, "role": role, "eval_s": time.perf_counter() - t0,
              "loadavg": list(os.getloadavg())}
        out["models"][role] = r
        ch, d, h = r["choice"], r["danger"], r["health"]
        log(f"[e4] tetris {run} gen {g} ({role}): agree={ch['agree']:.3f} (n={ch['n_teacher']}) "
            f"maxprob_ece={ch['maxprob']['ece']:.3f} conf_ece={ch['confidence']['ece']:.3f} | "
            f"danger brier={d['brier']:.3f} ece={d['ece']:.3f} auc={_fmt(d['auc'])} "
            f"(n={d['n']}, rate={d['base_rate']:.3f}) | health rho={_fmt(h['spearman_level'])} "
            f"| {r['eval_s']:.0f} s")
    return out


def run_backgammon(sel: tuple[str, dict, str], cfg: Mapping, gens: Sequence[int] | None, ref_kind: str,
                   log: Callable) -> dict:
    from ..engines.jev_backgammon import jev_search
    run, reg, reason = sel
    picks = pick_gens(reg, gens)
    champ_ref = C.load_jev("backgammon", run)          # current champion, read now
    out: dict[str, Any] = {"run": run, "run_reason": reason, "champion": reg["champion"], "picks": picks,
                           "models": {},
                           "reference": {"kind": ref_kind, "label": "Jev-2ply (champion net)"
                                         if ref_kind == "champion" else "Jev-2ply (same gen)",
                                         "champion": champ_ref.info(), "budget": "unlimited (no clock)"}}
    for role, g in picks.items():
        t0 = time.perf_counter()
        eng, info = _model_info("backgammon", run, g)
        net = champ_ref.model if ref_kind == "champion" else eng.model
        r = bg_eval(eng, jev_search(net, name="jev-2ply"), cfg)
        r |= {"model": info, "role": role, "eval_s": time.perf_counter() - t0,
              "loadavg": list(os.getloadavg())}
        out["models"][role] = r
        w, ch = r["win"], r["choice"]
        fmt = lambda v: "None" if v is None else f"{v:.3f}"
        log(f"[e4] backgammon {run} gen {g} ({role}): win brier={fmt(w['brier'])} ece={fmt(w['ece'])} "
            f"auc={fmt(w['auc'])} (n={w['n']}) | agree 2ply={fmt(ch['agree'])} (n={ch['n_ref']}) "
            f"maxprob_ece={fmt(ch['maxprob']['ece'])} | jev wr vs heur={r['jev_win_rate']:.3f} "
            f"| {r['eval_s']:.0f} s")
    return out


def main(argv: Sequence[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    C.add_common_args(ap)
    ap.add_argument("--gens", default=None, help="comma list of generations (applies to both games)")
    ap.add_argument("--bg-ref", choices=("champion", "self"), default="champion")
    ap.add_argument("--skip-tetris", action="store_true")
    ap.add_argument("--skip-backgammon", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    t0, m0 = time.perf_counter(), C.machine_info()
    cfg = CFG[a.quick]
    gens = [int(x) for x in a.gens.split(",")] if a.gens else None
    res: dict[str, Any] = {}
    # Resolve runs and validate --gens for every selected game before any (slow) work.
    sel = {g: select_run(g, r) for g, r, skip in (("tetris", a.run_tetris, a.skip_tetris),
                                                  ("backgammon", a.run_backgammon, a.skip_backgammon))
           if not skip}
    for g, (r, reg, why) in sel.items():
        pick_gens(reg, gens)
        print(f"[e4] {g}: run {r} ({why})")
    if "tetris" in sel:
        res["tetris"] = run_tetris(sel["tetris"], cfg, gens, print)
    if "backgammon" in sel:
        res["backgammon"] = run_backgammon(sel["backgammon"], cfg, gens, a.bg_ref, print)
    figs = []
    if not a.no_plot:
        (C.FIGURES / "quick").mkdir(parents=True, exist_ok=True)
        figs = [str(p.relative_to(C.ROOT)) for p in plot_reliability(res, a.quick)]
    config = {"cfg": cfg, "gens": gens, "bg_ref": a.bg_ref, "bins": BINS, "seed_offset": SEED_OFFSET,
              "seeds_note": "eval_seeds(game, n, offset=10_000); tetris clean offset 11_000"}
    path = C.write_results("e4_calibration", {**res, "figures": figs,
                                              "elapsed_s": time.perf_counter() - t0}, a.quick, config, m0)
    print(f"[e4] wrote {path.relative_to(C.ROOT)}; figures {figs}; {time.perf_counter() - t0:.0f} s; "
          f"load {os.getloadavg()[0]:.0f}")
    return res


if __name__ == "__main__":
    main()
