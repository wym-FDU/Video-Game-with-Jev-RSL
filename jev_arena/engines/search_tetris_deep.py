"""Deeper System-Two Tetris search: current -> preview -> expectation over the next piece.

* ply 1: placements a of the current piece, pruned to the ``beam1`` best by El-Tetris 1-ply.
* ply 2: placements b of the preview piece on afterstate(a), pruned to ``beam2`` by El-Tetris.
* ply 3: EXPECTATION over the unknown next piece p (7-bag aware, see ``next_piece_dist``)
  of max over placements c of p of the leaf value.

score(a) = first(a) + max_b [ first(b) + E_p max_c leaf(c) ] where, as in ``TetrisSearch``,
El-Tetris mode uses first(x) = landing/eroded El-Tetris terms of x and leaf = full El-Tetris
eval of placement c; ``value_fn`` mode uses first(x) = ``reward_scale * lines(x)`` and
leaf = ``value_fn(features of c)`` (a Q-value in lines, its ``lines`` column = c's clears).
A piece that cannot spawn / locks out scores -1e6. Ply-1 options outside the beam get
scores strictly below every beam option, ordered by their El-Tetris 1-ply score.
Probabilities = softmax(scores / temperature).

Next-piece distribution: ``state["next_dist"]`` ({piece: prob}) if given, else the pieces
left in the 7-bag inferred from ``state["bag_remaining"]`` (string) or from the live
session's piece history (``state["_session"].history`` + preview), else uniform over 7.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from ..games.tetris import PIECES, enumerate_placements, options_from_state
from ..games.tetris_features import EL_W, board_features
from ..jev import Choice, DecisionResult, Question, Timer, choice_answer, softmax
from .heuristic_tetris import TOPOUT_PENALTY
from .random_engine import neutral_answer


def bag_remaining(history: Sequence[str], preview: str) -> str:
    """Pieces that can be the one after ``preview`` under the 7-bag randomizer.

    ``history`` = all spawned pieces incl. the current one (bag-aligned from index 0).
    """
    n = len(history) + 1                       # index of the unknown next piece
    start = 7 * (n // 7)
    seen = set(list(history[start:]) + ([preview] if start <= len(history) else []))
    rem = "".join(p for p in PIECES if p not in seen)
    return rem or PIECES


def next_piece_dist(state: Mapping) -> dict[str, float]:
    if state.get("next_dist"):
        return dict(state["next_dist"])
    rem = state.get("bag_remaining")
    if rem is None:
        sess = state.get("_session")
        if sess is not None and getattr(sess, "history", None) and sess.pieces == state.get("pieces"):
            rem = bag_remaining(sess.history, state["preview"])
    rem = rem or PIECES
    return {p: 1.0 / len(rem) for p in rem}


def _el_first(pl) -> float:
    return EL_W[0] * pl.landing + EL_W[1] * pl.eroded


@dataclass
class TetrisDeepSearch:
    beam1: int = 8
    beam2: int = 6
    value_fn: Callable[[np.ndarray], np.ndarray] | None = None
    reward_scale: float = 1.0
    temperature: float = 1.0
    name: str = "search-deep"

    def _first(self, pl) -> float:
        return _el_first(pl) if self.value_fn is None else self.reward_scale * pl.lines

    def _feats(self, pls) -> np.ndarray:
        return board_features(np.array([p.rows for p in pls], dtype=np.int64),
                              np.array([p.landing for p in pls]), np.array([p.eroded for p in pls]),
                              np.array([p.lines for p in pls]))

    def _leaf(self, feats: np.ndarray) -> np.ndarray:
        return feats[:, :6] @ EL_W if self.value_fn is None \
            else np.asarray(self.value_fn(feats), float).reshape(-1)

    def action_scores(self, options, preview: str, dist: Mapping[str, float]) -> tuple[np.ndarray, int]:
        n = len(options)
        pls = [o.payload for o in options]
        el1 = self._feats(pls)[:, :6] @ EL_W - TOPOUT_PENALTY * np.array([p.topout for p in pls], float)
        order = np.argsort(-el1, kind="stable")
        beam = [int(i) for i in order[:self.beam1] if not pls[i].topout]
        scores = np.full(n, -TOPOUT_PENALTY)
        # level 2: preview placements of every beam option, pruned by El-Tetris
        nodes2: list[tuple[int, object]] = []          # (ply-1 index, placement b)
        for i in beam:
            sub = [s for s in enumerate_placements(pls[i].rows, preview) if not s.topout]
            if not sub:
                scores[i] = -TOPOUT_PENALTY + self._first(pls[i])
                continue
            el2 = self._feats(sub)[:, :6] @ EL_W
            nodes2 += [(i, sub[j]) for j in np.argsort(-el2, kind="stable")[:self.beam2]]
        # level 3: all placements of each possible next piece on every level-2 node
        pieces = [p for p, w in dist.items() if w > 0]
        weights = np.array([dist[p] for p in pieces], float)
        weights /= weights.sum()
        leaves, seg = [], []                           # seg[k] = (node, piece_idx, start, end)
        for k, (_, b) in enumerate(nodes2):
            for j, p in enumerate(pieces):
                sub = enumerate_placements(b.rows, p)
                seg.append((k, j, len(leaves), len(leaves) + len(sub)))
                leaves += sub
        n_leaves = len(leaves)
        exp_val = np.zeros(len(nodes2))
        if nodes2:
            best = np.full((len(nodes2), len(pieces)), -TOPOUT_PENALTY)
            if leaves:
                lv = self._leaf(self._feats(leaves)) - TOPOUT_PENALTY * np.array([l.topout for l in leaves], float)
                ne = [(k, j, s) for k, j, s, e in seg if e > s]
                if ne:
                    mx = np.maximum.reduceat(lv, np.array([s for _, _, s in ne]))
                    best[[k for k, _, _ in ne], [j for _, j, _ in ne]] = mx
            exp_val = best @ weights + np.array([self._first(b) for _, b in nodes2])
            for k, (i, _) in enumerate(nodes2):
                v = exp_val[k] + self._first(pls[i])
                scores[i] = v if scores[i] == -TOPOUT_PENALTY else max(scores[i], v)
        # options outside the beam: below every searched option, in El-Tetris order;
        # top-outs last
        rest = [int(i) for i in order[self.beam1:] if not pls[i].topout]
        if rest:
            floor = min(scores[i] for i in beam) if beam else 0.0
            for i in rest:
                scores[i] = floor - 1.0 - (el1[rest[0]] - el1[i])
        top = np.array([p.topout for p in pls])
        if top.any():
            scores[top] = scores.min() - TOPOUT_PENALTY
        return scores, n_leaves

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        meta: dict = {}
        with Timer() as t:
            answers, native = {}, {}
            for key, q in questions.items():
                if key == "action" and isinstance(q, Choice):
                    opts = options_from_state(state)
                    if opts:
                        scores, meta["leaves"] = self.action_scores(opts, state["preview"],
                                                                    next_piece_dist(state))
                    else:
                        scores, meta["leaves"] = np.zeros(0), 0
                    answers[key] = choice_answer([o.id for o in opts],
                                                 softmax(scores.tolist(), self.temperature))
                    native[key] = True
                else:
                    answers[key], native[key] = neutral_answer(q, state), False
        meta["native"] = native
        return DecisionResult(answers, self.name, t.ms, meta)
