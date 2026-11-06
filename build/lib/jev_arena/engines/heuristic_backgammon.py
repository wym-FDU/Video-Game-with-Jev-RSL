"""Hand-written backgammon evaluation and 1-ply engine over afterstates.

``afterstate_score(A)`` scores positions in the perspective of the player who
just moved (opponent on roll), vectorised over a batch [n, 28]. Terms:
pip-count race, blot exposure weighted by direct/indirect shots and by the
pips lost when hit, made points (home board, bar point, anchors), longest
prime, checkers on the bar (hitting), stacking, out-of-play checkers on 1-2,
back checkers, bear-off progress. Pure races
use a scaled pip lead plus a small bear-off efficiency term. Non-terminal
scores are squashed by tanh into (-1, 1); wins score the points won (1/2/3).

``heuristic_value(P)`` is the same evaluation for the side *to move* in P
(``-afterstate_score(flip(P))``), the value_fn convention used by search.
Weights are hand-set then checked by coordinate search with paired 1000-game
self-play matches; this is not a published evaluator (no PUBEVAL weights).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from ..games.backgammon import legal_moves_cached, position_from_observation
from ..jev import (ChoiceAnswer, DecisionResult, NoulAnswer, Timer, choice_answer,
                   score_answer, softmax)

_FLIP_IDX = np.array((25,) + tuple(range(24, 0, -1)) + (0, 27, 26))
_FLIP_SIGN = np.array([1] + [-1] * 24 + [1, 1, 1], dtype=np.int16)
_PTS = np.arange(1, 25, dtype=np.int32)


def flip_batch(p: np.ndarray) -> np.ndarray:
    return p[:, _FLIP_IDX] * _FLIP_SIGN


def _shots_table() -> np.ndarray:
    """SHOTS[mask] = rolls (of 36) hitting at some distance d (bit d-1, d<=12).

    Ignores intermediate blocking for combination shots (approximation).
    """
    reach = []
    for a in range(1, 7):
        for b in range(1, 7):
            r = {a, b} if a != b else {a, 2 * a, 3 * a, 4 * a}
            if a != b:
                r.add(a + b)
            reach.append(sum(1 << (d - 1) for d in r if d <= 12))
    return np.array([sum(1 for m in reach if m & k) for k in range(4096)], dtype=np.float32)


_SHOTS = _shots_table() / 36.0
# value of owning a made point, by point number (index 0 = point 1)
_POINT_W = np.array([0.04, 0.06, 0.08, 0.10, 0.12, 0.10,     # home board
                     0.09, 0.05, 0.03, 0.03, 0.02, 0.02,     # bar point, outfield
                     0.02, 0.02, 0.02, 0.02, 0.02, 0.03,
                     0.05, 0.07, 0.07, 0.04, 0.03, 0.02],    # anchors in opp home
                    dtype=np.float32)
_PRIME_W = np.array([0, 0, 0, 0.03, 0.08, 0.16, 0.30] + [0.30] * 18, dtype=np.float32)
_HIT_COST = (0.08 + 0.012 * (25 - _PTS)).astype(np.float32)   # pips lost when hit at p
_SHIFT = (25 - _PTS).astype(np.int64)
_BIT = (1 << (24 - np.arange(0, 25, dtype=np.int64)))         # bit of opponent at point q


def _longest_run(made: np.ndarray) -> np.ndarray:
    run = np.zeros(made.shape[0], dtype=np.int32)
    best = run.copy()
    for k in range(made.shape[1]):
        run = (run + 1) * made[:, k]
        np.maximum(best, run, out=best)
    return best


@dataclass(frozen=True)
class Weights:
    """Scale factors of the evaluation terms (hand-tuned by paired self-play)."""
    pip: float = 0.012
    points: float = 1.0
    prime: float = 1.0
    risk: float = 1.0
    risk_home: float = 0.12        # extra blot cost per opponent home-board point
    bar: float = 0.12
    bar_home: float = 0.04
    stack: float = 0.01
    off: float = 0.03
    race: float = 1.6
    deep: float = 0.05             # per checker on points 1-2 during contact (out of play)
    back: float = 0.10             # per checker still in the opponent's home board / bar


DEFAULT_WEIGHTS = Weights()


def afterstate_score(after: np.ndarray, w: Weights = DEFAULT_WEIGHTS) -> np.ndarray:
    """[n, 28] afterstates (mover perspective, opponent to roll) -> [n] score."""
    a = np.asarray(after, dtype=np.int32).reshape(-1, 28)
    b = a[:, 1:25]
    me, op = np.maximum(b, 0), np.maximum(-b, 0)
    bar_me, bar_op, off_me, off_op = a[:, 0], a[:, 25], a[:, 26], a[:, 27]
    pip_me = me @ _PTS + 25 * bar_me
    pip_op = op @ (25 - _PTS) + 25 * bar_op

    has_me, has_op = me > 0, op > 0
    rear_me = np.where(has_me.any(1), 24 - np.argmax(has_me[:, ::-1], 1), 0)
    rear_me = np.where(bar_me > 0, 25, rear_me)
    front_op = np.where(has_op.any(1), np.argmax(has_op, 1) + 1, 25)
    front_op = np.where(bar_op > 0, 0, front_op)
    contact = rear_me > front_op

    # race: opponent is on roll (~ +4 pips for them), spread grows with length
    lead = (pip_op - pip_me - 4).astype(np.float32)
    race = w.race * lead / (0.08 * pip_me + 4.0) + 0.02 * off_me \
        - 0.01 * np.maximum(me - 3, 0).sum(1)

    made_me, made_op = me >= 2, op >= 2
    home_me = made_me[:, 0:6].sum(1)
    home_op = made_op[:, 18:24].sum(1)                       # opp home = our 19..24
    points = w.points * (made_me @ _POINT_W - made_op[:, ::-1] @ _POINT_W)
    prime = w.prime * (_PRIME_W[_longest_run(made_me)] - _PRIME_W[_longest_run(made_op[:, ::-1])])

    # opponent presence bits (q = 0 is their bar entry side); blot at p hit from q < p
    pres = np.concatenate([(bar_op > 0)[:, None], has_op], axis=1).astype(np.int64)
    r_bits = pres @ _BIT
    masks = (r_bits[:, None] >> _SHIFT[None, :]) & 0xFFF
    shots = _SHOTS[masks]                                     # [n, 24] prob. of being hit
    blots = (me == 1)
    risk = w.risk * (blots * shots * _HIT_COST).sum(1) * (1.0 + w.risk_home * home_op)

    bar = bar_op * (w.bar + w.bar_home * home_me) - bar_me * (w.bar + w.bar_home * home_op)
    stack = w.stack * (np.maximum(me - 4, 0).sum(1) - np.maximum(op - 4, 0).sum(1))
    deep = w.deep * (me[:, 0:2].sum(1) - op[:, 22:24].sum(1))
    back = w.back * ((me[:, 18:24].sum(1) + bar_me) - (op[:, 0:6].sum(1) + bar_op))
    cont = w.pip * (pip_op - pip_me) + points + prime - risk + bar - stack \
        + w.off * (off_me - off_op) - deep - back

    score = np.tanh(np.where(contact, cont, race))
    # terminal wins: points won (1 / 2 gammon / 3 backgammon)
    win = off_me >= 15
    if win.any():
        bg = (bar_op > 0) | (op[:, 0:6].sum(1) > 0)
        pts = np.where(off_op > 0, 1.0, np.where(bg, 3.0, 2.0))
        score = np.where(win, pts, score)
    return score.astype(np.float32)


def heuristic_value(positions: np.ndarray) -> np.ndarray:
    """[n, 28] positions with the perspective player on roll -> [n] equity for that player."""
    p = np.asarray(positions, dtype=np.int16).reshape(-1, 28)
    return -afterstate_score(flip_batch(p))


def options_from_state(state: Mapping[str, Any]) -> tuple[list[str], list[tuple]]:
    """(ids, afterstates) rebuilt from the JSON observation (cached move generation)."""
    if state.get("done"):
        return [], []
    mv = legal_moves_cached(position_from_observation(state), *(int(d) for d in state["dice"]))
    return [m for m, _ in mv], [a for _, a in mv]


def neutral_heads(questions: Mapping[str, Any], answers: dict) -> None:
    """Neutral answers for 'win' (0.5) and 'outcome' (uniform), in place."""
    if "win" in questions:
        answers["win"] = NoulAnswer(0.5)
    if "outcome" in questions:
        lv = list(questions["outcome"].levels)
        answers["outcome"] = score_answer(lv, [1.0 / len(lv)] * len(lv))


class BackgammonHeuristic:
    """1-ply: pick the afterstate with the highest ``afterstate_score``."""

    def __init__(self, temperature: float = 0.05, weights: Weights = DEFAULT_WEIGHTS,
                 name: str = "bg_heuristic"):
        self.temperature = temperature
        self.weights = weights
        self.name = name

    def scores(self, afterstates: list[tuple]) -> np.ndarray:
        return afterstate_score(np.array(afterstates, dtype=np.int16), self.weights)

    def decide(self, state: dict, questions: Mapping[str, Any]) -> DecisionResult:
        with Timer() as t:
            ids, afters = options_from_state(state)
            answers: dict = {}
            if "action" in questions:
                if ids:
                    sc = self.scores(afters)
                    answers["action"] = choice_answer(ids, softmax(sc.tolist(), self.temperature))
                else:
                    answers["action"] = ChoiceAnswer(None, {}, 0.0)
            neutral_heads(questions, answers)
        return DecisionResult(answers, self.name, t.ms,
                              {"native": {"action": True, "win": False, "outcome": False},
                               "evals": len(ids)})
