"""Paired statistics for the RSL promotion gate.

``paired_test`` takes per-pair differences (candidate - champion on identical
seeds / dice) and promotes iff ``mean > min_effect`` and ONE one-sided level-
``alpha`` test rejects "no improvement":

* ``rule="boot"`` (default): one-sided *expanded* percentile bootstrap: the
  ``alpha``-quantile of the bootstrap means, widened about the mean by
  ``sqrt(n/(n-1)) * t_{n-1}/z`` (Hesterberg) so small samples keep level
  ``alpha``, is > 0 (``lcb``). Uses magnitudes: suits points / equity / lines.
* ``rule="sign"``: exact one-sided sign test on wins vs losses (ties dropped).
* ``rule="both"``: both tests (old behaviour; real level ~ alpha/2-alpha/3).

``ci_low``/``ci_high`` are the two-sided 95 % (expanded) interval, for
reporting only. ``n < 2`` never promotes. Binomial tails are exact sums in log space (lgamma), accurate
for n up to 10^4 and beyond.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

import numpy as np


def _log_comb(n: int, k: int) -> float:
    if n <= 1000:
        return math.log(math.comb(n, k))
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _logsumexp(xs: list[float]) -> float:
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def binom_sf(k: int, n: int, p: float = 0.5) -> float:
    """P(X >= k), X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    term = lambda i: _log_comb(n, i) + i * lp + (n - i) * lq
    if k > n * p:       # sum the (small) upper tail directly
        return min(1.0, math.exp(_logsumexp([term(i) for i in range(k, n + 1)])))
    return max(0.0, 1.0 - math.exp(_logsumexp([term(i) for i in range(0, k)])))


def win_rate_test(wins: int, n: int, p0: float = 0.5) -> float:
    """One-sided exact binomial p-value for H1: win rate > p0."""
    return binom_sf(int(wins), int(n), p0) if n > 0 else 1.0


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def bootstrap_means(x: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(x)
    out = np.empty(n_boot)
    step = max(1, 2_000_000 // max(n, 1))      # cap index matrix at ~2M entries
    for s in range(0, n_boot, step):
        m = min(step, n_boot - s)
        out[s:s + m] = x[rng.integers(0, n, size=(m, n))].mean(axis=1)
    return out


GATE_RULES = ("boot", "sign", "both")


def t_quantile(p: float, df: int) -> float:
    """Student-t quantile via Cornish-Fisher (rel. err < 1e-3 for df >= 5)."""
    z = NormalDist().inv_cdf(p)
    if df <= 0:
        return math.inf if p > 0.5 else -math.inf
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def paired_test(diffs: Sequence[float], alpha: float = 0.05, n_boot: int = 5000, seed: int = 0,
                min_effect: float = 0.0, rule: str = "boot") -> dict:
    if rule not in GATE_RULES:
        raise ValueError(f"rule must be one of {GATE_RULES}, got {rule!r}")
    x = np.asarray(diffs, dtype=np.float64)
    n = int(x.size)
    wins, losses = int((x > 0).sum()), int((x < 0).sum())
    ties = n - wins - losses
    res = {"n": n, "wins": wins, "losses": losses, "ties": ties, "alpha": alpha,
           "min_effect": min_effect, "rule": rule}
    if n == 0:
        res.update(mean=None, sd=None, ci_low=None, ci_high=None, lcb=None,
                   p_sign=1.0, p_boot=1.0, promote=False)
        return res
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    bm = bootstrap_means(x, n_boot, seed)
    ps = [0.025, 0.975, alpha]
    qs = np.percentile(bm, [100.0 * q for q in ps])
    nd, k = NormalDist(), math.sqrt(n / (n - 1)) if n > 1 else 1.0
    lo, hi, lcb = ((float(mean + (qv - mean) * k * abs(t_quantile(q, n - 1) / nd.inv_cdf(q)))
                    if n > 1 else mean) for q, qv in zip(ps, qs))
    p_sign = binom_sf(wins, wins + losses, 0.5) if wins + losses else 1.0
    p_boot = float((bm <= 0).mean())
    ok_boot, ok_sign = n > 1 and lcb > 0, n > 1 and p_sign < alpha
    ok = {"boot": ok_boot, "sign": ok_sign, "both": ok_boot and ok_sign}[rule]
    res.update(mean=mean, sd=sd, ci_low=lo, ci_high=hi, lcb=lcb, p_sign=p_sign, p_boot=p_boot,
               promote=bool(mean > min_effect and ok))
    return res
