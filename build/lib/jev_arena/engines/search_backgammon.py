"""System-Two backgammon search: 2-ply expectimax over opponent dice.

For each candidate afterstate A the opponent's 21 rolls are enumerated
(doubles 1/36, others 2/36); for each roll the opponent picks the reply that
minimises our equity under ``value_fn`` and the roll values are averaged:

    E(A) = sum_r w_r * min_{R in replies(flip(A), r)} value_fn(flip(R))

``value_fn(positions[n, 28] int16) -> equity[n]`` evaluates positions in the
perspective of the side to move (default: heuristic_value). Immediate wins
score their points (1/2/3) exactly. All leaves of one decision are evaluated
in a single batched ``value_fn`` call. Probabilities = softmax(E / T).

``blend`` mixes in the static 1-ply value, E' = (1-b) E + b (-value_fn(flip(A))).
With the hand-written heuristic, b = 0.5 measured clearly stronger than pure
2-ply (paired 1000-game matches vs the 1-ply heuristic: +0.17 vs +0.07 ppg),
so that is the default for the heuristic evaluator; a supplied value_fn
defaults to pure 2-ply (b = 0).

Real-time: with a move clock the engine is anytime. Candidates are searched in
1-ply order, in chunks, until ``time_fraction`` of ``state["move_time_ms"]``
(or ``max_ms``) would be exceeded; unsearched candidates rank below searched
ones by their 1-ply value. Without a clock or budget the search is exhaustive
and fully deterministic.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping

import numpy as np

from ..games.backgammon import ROLLS, afterstates, flip, pip_counts, win_points
from ..jev import ChoiceAnswer, DecisionResult, Timer, choice_answer, softmax
from .heuristic_backgammon import flip_batch, heuristic_value, neutral_heads, options_from_state

ValueFn = Callable[[np.ndarray], np.ndarray]
# pips the roller can move with each roll; finishing needs pip count <= this
_ROLL_PIPS = tuple(4 * d1 if d1 == d2 else d1 + d2 for d1, d2, _ in ROLLS)


def expectimax2(afters: list[tuple], value_fn: ValueFn = heuristic_value) -> np.ndarray:
    """2-ply expected equity (mover's view) of each afterstate."""
    n = len(afters)
    eq = np.zeros(n, dtype=np.float64)
    leaves: list[tuple] = []
    seg: list[tuple[int, float, int]] = []          # (afterstate idx, roll weight, leaf count)
    for i, a in enumerate(afters):
        w = win_points(a)
        if w:
            eq[i] = w
            continue
        b = flip(a)
        pips = pip_counts(b)[0]               # includes 25 per bar checker
        for (d1, d2, wr), roll_pips in zip(ROLLS, _ROLL_PIPS):
            reps = afterstates(b, d1, d2)
            best_win = max(map(win_points, reps)) if pips <= roll_pips else 0
            if best_win:
                eq[i] -= wr * best_win
                continue
            leaves.extend(reps)
            seg.append((i, wr, len(reps)))
    if leaves:
        vals = value_fn(flip_batch(np.array(leaves, dtype=np.int16)))
        starts = np.cumsum([0] + [c for _, _, c in seg[:-1]])
        mins = np.minimum.reduceat(np.asarray(vals, dtype=np.float64), starts)
        idx = np.array([s[0] for s in seg])
        wts = np.array([s[1] for s in seg])
        np.add.at(eq, idx, wts * mins)
    return eq


class BackgammonSearch:
    """2-ply expectimax engine.

    ``top_k`` prunes candidates by 1-ply score; ``time_fraction`` / ``max_ms``
    bound the search time (anytime, see module docstring); ``chunk`` =
    candidates per batched ``value_fn`` call in budgeted mode.
    """

    def __init__(self, value_fn: ValueFn | None = None, temperature: float = 0.05,
                 top_k: int | None = None, blend: float | None = None,
                 time_fraction: float | None = 0.5, max_ms: float | None = None,
                 chunk: int = 8, name: str = "bg_search2"):
        self.blend = (0.5 if value_fn is None else 0.0) if blend is None else blend
        self.value_fn = value_fn or heuristic_value
        self.temperature = temperature
        self.top_k = top_k
        self.time_fraction = time_fraction
        self.max_ms = max_ms
        self.chunk = max(1, chunk)
        self.name = name
        self.last_searched = 0

    def static(self, afters: list[tuple]) -> np.ndarray:
        """1-ply value of afterstates (mover's view) under value_fn; wins = points."""
        arr = np.array(afters, dtype=np.int16)
        pts = np.array([win_points(a) for a in afters], dtype=np.float64)
        return np.where(pts > 0, pts, -np.asarray(self.value_fn(flip_batch(arr)), dtype=np.float64))

    def _search(self, afters: list[tuple], one: np.ndarray | None) -> np.ndarray:
        eq = expectimax2(afters, self.value_fn)
        if self.blend:
            eq = (1.0 - self.blend) * eq + self.blend * (self.static(afters) if one is None else one)
        return eq

    def budget_ms(self, state: Mapping[str, Any]) -> float | None:
        """Search budget for this decision (None = unlimited)."""
        mt = state.get("move_time_ms")
        b = None if mt is None or self.time_fraction is None else self.time_fraction * float(mt)
        if self.max_ms is not None:
            b = self.max_ms if b is None else min(b, self.max_ms)
        return b

    def equities(self, afters: list[tuple], budget_ms: float | None = None,
                 t0: float | None = None) -> np.ndarray:
        """Equity per afterstate; ``t0`` = perf_counter() at decision start (default: now).

        Sets ``last_searched`` = number of candidates searched at 2 ply.
        """
        t0 = time.perf_counter() if t0 is None else t0
        n = len(afters)
        k = n if self.top_k is None else min(self.top_k, n)
        if budget_ms is None and k == n:
            self.last_searched = n
            return self._search(afters, None)
        one = self.static(afters)
        order = np.argsort(-one, kind="stable")[:k]
        eq = np.full(n, -np.inf)
        done, per_chunk = 0, 0.0
        while done < k:
            elapsed = (time.perf_counter() - t0) * 1e3
            if done and budget_ms is not None and elapsed + per_chunk > budget_ms:
                break                                  # next chunk would overrun the budget
            idx = order[done:done + self.chunk]
            c0 = time.perf_counter()
            eq[idx] = self._search([afters[i] for i in idx], one[idx])
            per_chunk = max(per_chunk, (time.perf_counter() - c0) * 1e3)
            done += len(idx)
        keep = order[:done]
        rest = np.setdiff1d(np.arange(n), keep)
        if len(rest):
            # unsearched options rank below every searched one, ordered by 1-ply score
            eq[rest] = eq[keep].min() - 1.0 + 0.1 * np.tanh(one[rest])
        self.last_searched = done
        return eq

    def decide(self, state: dict, questions: Mapping[str, Any]) -> DecisionResult:
        searched = 0
        budget = self.budget_ms(state)
        with Timer() as t:
            t0 = time.perf_counter()
            ids, afters = options_from_state(state)
            answers: dict = {}
            if "action" in questions:
                if len(ids) == 1:
                    answers["action"] = choice_answer(ids, [1.0])
                elif ids:
                    eq = self.equities(afters, budget, t0)
                    searched = self.last_searched
                    answers["action"] = choice_answer(ids, softmax(eq.tolist(), self.temperature))
                else:
                    answers["action"] = ChoiceAnswer(None, {}, 0.0)
            neutral_heads(questions, answers)
        return DecisionResult(answers, self.name, t.ms,
                              {"native": {"action": True, "win": False, "outcome": False},
                               "candidates": len(ids), "searched": searched,
                               "budget_ms": budget, "truncated": searched < len(ids) > 1})
