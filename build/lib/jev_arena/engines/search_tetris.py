"""System-Two Tetris search: 2-ply over current + preview piece.

score(a) = max over preview placements b on afterstate(a) of the leaf value.
Default leaf = El-Tetris eval of the final board (board terms + landing/eroded
of piece b) plus the landing/eroded terms of piece a. With ``value_fn`` the
leaf is ``value_fn(features[m, N_FEATURES]) -> [m]`` of placement b on
afterstate(a) (row features as in ``tetris_features``; its ``lines`` column is
piece b's clears) plus ``reward_scale * lines(a)``, so piece a's clears are
credited; ``value_fn`` should therefore be in units of lines (a Q-value of
placement b). Afterstates where the preview piece cannot spawn, or that lock
out, score -1e6 plus piece a's term. Probabilities = softmax(scores / temperature).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from ..games.tetris import enumerate_placements, options_from_state
from ..games.tetris_features import EL_W, board_features
from ..jev import Choice, DecisionResult, Question, Timer, choice_answer, softmax
from .heuristic_tetris import TOPOUT_PENALTY
from .random_engine import neutral_answer


@dataclass
class TetrisSearch:
    temperature: float = 1.0
    value_fn: Callable[[np.ndarray], np.ndarray] | None = None
    reward_scale: float = 1.0            # weight of piece a's lines (value_fn mode)
    name: str = "search-2ply"

    def action_scores(self, options, preview: str) -> tuple[np.ndarray, int]:
        n = len(options)
        rows, landing, eroded, lines, topout, starts = [], [], [], [], [], []
        first = np.zeros(n)
        el = self.value_fn is None
        for i, o in enumerate(options):
            pl = o.payload
            first[i] = (EL_W[0] * pl.landing + EL_W[1] * pl.eroded) if el \
                else self.reward_scale * pl.lines
            sub = [] if pl.topout else enumerate_placements(pl.rows, preview)
            starts.append(len(rows))
            for s in sub:
                rows.append(s.rows)
                landing.append(s.landing)
                eroded.append(s.eroded)
                lines.append(s.lines)
                topout.append(s.topout)
        scores = np.full(n, -TOPOUT_PENALTY) + first
        if not rows:
            return scores, 0
        feats = board_features(np.array(rows, dtype=np.int64), np.array(landing),
                               np.array(eroded), np.array(lines))
        leaf = feats[:, :6] @ EL_W if el else np.asarray(self.value_fn(feats), float).reshape(-1)
        leaf = leaf - TOPOUT_PENALTY * np.array(topout, float)
        ends = starts[1:] + [len(rows)]
        nonempty = np.array([e > s for s, e in zip(starts, ends)])
        if nonempty.any():
            idx = np.array(starts)[nonempty]
            scores[nonempty] = np.maximum.reduceat(leaf, idx) + first[nonempty]
        return scores, len(rows)

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        meta: dict = {}
        with Timer() as t:
            answers, native = {}, {}
            for key, q in questions.items():
                if key == "action" and isinstance(q, Choice):
                    opts = options_from_state(state)
                    scores, meta["leaves"] = (self.action_scores(opts, state["preview"])
                                              if opts else (np.zeros(0), 0))
                    answers[key] = choice_answer([o.id for o in opts],
                                                 softmax(scores.tolist(), self.temperature))
                    native[key] = True
                else:
                    answers[key], native[key] = neutral_answer(q, state), False
        meta["native"] = native
        return DecisionResult(answers, self.name, t.ms, meta)
