"""Deadline-aware System-One / System-Two router plus a UCB1 bandit over its threshold.

``RouterEngine`` asks System One (Jev) first. If the confidence of its
``action`` Choice is below ``tau`` and the remaining deadline budget (after
System One's own latency) exceeds the predicted System-Two latency plus a
safety margin, System Two answers ``action``; all other heads keep System One's
answers. A missing / ``None`` System-One action counts as confidence 0 (if
there are options). System Two's answer is used only if it is valid for the
question (choice and probability keys among the option ids); otherwise System
One's answer is kept and ``meta['s2_fallback']`` / ``meta['s2_invalid']`` set.

``LatencyModel`` discards the first ``warmup`` observations (model load / JIT),
uses the median until ``q_min_obs`` observations and the ``q`` quantile after,
so a single cold call cannot block escalation forever. This mirrors the HW1/HW2 ModelRouter
RSL (cheap/fast vs slow/strong), with ``tau`` learned by ``UCBThresholdBandit``.

Latency accounting: the harness times the whole ``decide`` call. Only when a
sub-engine reports ``meta['sim_latency_ms']`` does the router report a
``sim_latency_ms`` itself (sum over the engines called, each one's sim value
if present, else its measured wall time). The same per-engine value feeds the
deadline check and the System-Two latency model.

``run_bandit`` gives every arm the same seed sequence (arm i's k-th pull plays
``seeds[k % len(seeds)]``), so arm means are comparable and per-seed paired
comparisons can be read off the trajectory.
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..jev import Choice, ChoiceAnswer, DecisionEngine, DecisionResult, Question


# ----------------------------------------------------------- latency model

class LatencyModel:
    """Robust online latency prediction over the last ``window`` observations.

    ``prior_ms`` until ``min_obs`` (post-warm-up) observations, then the median
    until ``q_min_obs``, then the ``q`` quantile. The first ``warmup`` updates
    are discarded (counted in ``n_warmup``).
    """

    def __init__(self, prior_ms: float = 50.0, window: int = 200, q: float = 0.9,
                 min_obs: int = 3, q_min_obs: int = 20, warmup: int = 1):
        self.prior_ms, self.q, self.min_obs, self.q_min_obs = float(prior_ms), q, min_obs, q_min_obs
        self.warmup, self.n_warmup = int(warmup), 0
        self.obs: deque[float] = deque(maxlen=window)
        self._cache: float | None = None

    def update(self, ms: float) -> None:
        if self.n_warmup < self.warmup:
            self.n_warmup += 1
            return
        self.obs.append(float(ms))
        self._cache = None

    def predict(self) -> float:
        n = len(self.obs)
        if n < self.min_obs:
            return self.prior_ms
        if self._cache is None:
            q = self.q if n >= self.q_min_obs else 0.5
            self._cache = float(np.quantile(np.fromiter(self.obs, float, n), q))
        return self._cache

    def __len__(self) -> int:
        return len(self.obs)


# ------------------------------------------------------------- deadlines

def tetris_deadline(state: Mapping[str, Any], n_inputs: float = 6.0) -> float | None:
    """ms before the piece can no longer reach most placements (realtime only)."""
    if not state.get("realtime"):
        return None
    return float(state["time_to_lock_ms"]) - n_inputs * float(state.get("input_ms", 16.7))


def backgammon_deadline(state: Mapping[str, Any]) -> float | None:
    mt = state.get("move_time_ms")
    return None if mt is None else float(mt)


# ---------------------------------------------------------------- router

def _valid_choice(ans: Any, q: Question) -> bool:
    if not isinstance(ans, ChoiceAnswer) or ans.choice is None:
        return False
    opts = q.options if isinstance(q, Choice) else None
    if opts is None:
        return True
    return ans.choice in opts and all(k in opts for k in ans.probabilities)


def _lat(res: DecisionResult, wall_ms: float) -> tuple[float, bool]:
    """(effective latency, was it simulated)."""
    if res.meta and "sim_latency_ms" in res.meta:
        return float(res.meta["sim_latency_ms"]), True
    return wall_ms, False


class RouterEngine(DecisionEngine):
    def __init__(self, system1: DecisionEngine, system2: DecisionEngine, tau: float,
                 deadline_fn: Callable[[dict], float | None],
                 s2_latency: LatencyModel | None = None, safety_ms: float = 5.0,
                 name: str = "router"):
        self.system1, self.system2, self.tau = system1, system2, float(tau)
        self.deadline_fn = deadline_fn
        self.s2_latency = s2_latency if s2_latency is not None else LatencyModel()
        self.safety_ms, self.name = float(safety_ms), name
        self.reset_stats()

    def reset_stats(self) -> None:
        self.n_decisions = self.n_escalated = self.n_skipped = self.n_low_conf = 0
        self.n_s2_invalid = 0

    @property
    def escalation_rate(self) -> float:
        return self.n_escalated / self.n_decisions if self.n_decisions else 0.0

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        t0 = time.perf_counter()
        r1 = self.system1.decide(state, questions)
        t1 = time.perf_counter()
        s1_ms, sim1 = _lat(r1, (t1 - t0) * 1000.0)
        a1 = r1.answers.get("action")
        qa = questions.get("action")
        has_opts = not isinstance(qa, Choice) or len(qa.options) > 0
        if isinstance(a1, ChoiceAnswer) and a1.choice is not None:
            conf = float(a1.confidence)
        else:                               # no usable S1 action: escalate if there is a choice
            conf = 0.0 if has_opts else 1.0
        answers = dict(r1.answers)
        meta: dict[str, Any] = {"s1": r1.engine, "s2": self.system2.name, "tau": self.tau,
                                "confidence": conf, "s1_latency_ms": s1_ms, "s2_latency_ms": None,
                                "escalated": False, "skipped_for_deadline": False,
                                "deadline_ms": None, "s2_pred_ms": None}
        if "native" in r1.meta:
            meta["native"] = r1.meta["native"]
        self.n_decisions += 1
        sim_total, any_sim = s1_ms, sim1
        if "action" in questions and has_opts and conf < self.tau:
            self.n_low_conf += 1
            dl = self.deadline_fn(state)
            pred = self.s2_latency.predict()
            meta["deadline_ms"], meta["s2_pred_ms"] = dl, pred
            if dl is None or dl - s1_ms > pred + self.safety_ms:
                r2 = self.system2.decide(state, {"action": questions["action"]})
                s2_ms, sim2 = _lat(r2, (time.perf_counter() - t1) * 1000.0)
                self.s2_latency.update(s2_ms)
                sim_total, any_sim = sim_total + s2_ms, any_sim or sim2
                a2 = r2.answers.get("action")
                meta.update(escalated=True, s2_latency_ms=s2_ms)
                self.n_escalated += 1
                if _valid_choice(a2, questions["action"]):
                    answers["action"] = a2
                else:
                    meta["s2_fallback"] = True
                    meta["s2_invalid"] = isinstance(a2, ChoiceAnswer) and a2.choice is not None
                    self.n_s2_invalid += 1
                if r2.meta:
                    meta["s2_meta"] = {k: v for k, v in r2.meta.items() if k != "sim_latency_ms"}
            else:
                meta["skipped_for_deadline"] = True
                self.n_skipped += 1
        if any_sim:
            meta["sim_latency_ms"] = sim_total
        return DecisionResult(answers, self.name, (time.perf_counter() - t0) * 1000.0, meta)


# ---------------------------------------------------------------- bandit

class UCBThresholdBandit:
    """UCB1 over threshold arms; rewards min-max normalised over all rewards seen so far."""

    def __init__(self, arms: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.01), c: float = 1.0,
                 seed: int = 0):
        self.arms = [float(a) for a in arms]
        self.c, self.seed = float(c), seed
        self.rng = random.Random(seed)
        self.counts = [0] * len(self.arms)
        self.sums = [0.0] * len(self.arms)       # raw reward sums
        self.lo, self.hi = math.inf, -math.inf
        self.t = 0

    def _norm_mean(self, i: int) -> float:
        m = self.sums[i] / self.counts[i]
        span = self.hi - self.lo
        return 0.5 if span <= 0 else (m - self.lo) / span

    def select(self) -> int:
        unplayed = [i for i, n in enumerate(self.counts) if n == 0]
        if unplayed:
            return unplayed[0]
        lt = math.log(max(self.t, 1))
        ucb = [self._norm_mean(i) + self.c * math.sqrt(2.0 * lt / self.counts[i])
               for i in range(len(self.arms))]
        best = max(ucb)
        return self.rng.choice([i for i, u in enumerate(ucb) if u >= best - 1e-12])

    def update(self, i: int, reward: float) -> None:
        r = float(reward)
        self.counts[i] += 1
        self.sums[i] += r
        self.lo, self.hi = min(self.lo, r), max(self.hi, r)
        self.t += 1

    def best_arm(self) -> int:
        played = [i for i, n in enumerate(self.counts) if n]
        return max(played, key=lambda i: self.sums[i] / self.counts[i]) if played else 0

    def state_dict(self) -> dict:
        return {"arms": self.arms, "c": self.c, "seed": self.seed, "counts": list(self.counts),
                "sums": list(self.sums), "t": self.t,
                "lo": self.lo if math.isfinite(self.lo) else None,   # strict JSON: no Infinity
                "hi": self.hi if math.isfinite(self.hi) else None,
                "rng": self.rng.getstate()}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.arms, self.c, self.seed = [float(a) for a in d["arms"]], float(d["c"]), d["seed"]
        self.counts, self.sums = list(d["counts"]), [float(s) for s in d["sums"]]
        self.t = int(d["t"])
        self.lo = math.inf if d.get("lo") is None else float(d["lo"])
        self.hi = -math.inf if d.get("hi") is None else float(d["hi"])
        if "rng" in d:
            st = d["rng"]
            self.rng.setstate((st[0], tuple(st[1]), st[2]))

    def summary(self) -> dict:
        b = self.best_arm()
        return {"t": self.t, "best_arm": b, "best_tau": self.arms[b],
                "arms": [{"tau": a, "n": n, "mean": (s / n if n else None)}
                         for a, n, s in zip(self.arms, self.counts, self.sums)]}


def run_bandit(make_engine: Callable[[float], Any], play_fn: Callable[[Any, int], float],
               episodes: int, seeds: Sequence[int], bandit: UCBThresholdBandit | None = None
               ) -> list[dict]:
    """Per episode: pick arm i, build engine, play its next seed, update bandit.

    Arm i's k-th pull uses ``seeds[k % len(seeds)]`` (k = pulls of arm i so far), so
    every arm sees the same seed sequence and arm means are not confounded with seeds.
    """
    bandit = bandit if bandit is not None else UCBThresholdBandit()
    traj = []
    for ep in range(episodes):
        i = bandit.select()
        tau = bandit.arms[i]
        eng = make_engine(tau)
        if hasattr(eng, "reset_stats"):
            eng.reset_stats()
        seed = int(seeds[bandit.counts[i] % len(seeds)])
        reward = float(play_fn(eng, seed))
        bandit.update(i, reward)
        traj.append({"episode": ep, "arm": i, "tau": tau, "seed": seed, "reward": reward,
                     "escalation_rate": float(getattr(eng, "escalation_rate", float("nan")))})
    return traj
