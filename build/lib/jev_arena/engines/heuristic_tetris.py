"""El-Tetris (Dellacherie-style) 1-ply Tetris engine.

Scores every afterstate with ``EL_TETRIS_WEIGHTS``; probabilities are
``softmax(score / temperature)``. Uses ``state["_session"]`` for cached option
payloads when present (see ``games/tetris.py``), else rebuilds options from the
serialised state. ``danger`` / ``health`` get neutral answers (native False).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from ..games.tetris import options_from_state
from ..games.tetris_features import el_tetris_scores, placement_features
from ..jev import Choice, DecisionResult, Question, Timer, choice_answer, softmax
from .random_engine import neutral_answer

TOPOUT_PENALTY = 1e6


def tetris_action_scores(options, value_fn=None) -> np.ndarray:
    """1-ply scores for Option list (El-Tetris or value_fn(features) -> [n])."""
    pls = [o.payload for o in options]
    feats = placement_features(pls)
    scores = el_tetris_scores(feats) if value_fn is None else np.asarray(value_fn(feats), float)
    return scores - TOPOUT_PENALTY * np.array([p.topout for p in pls], float)


@dataclass
class TetrisElTetris:
    temperature: float = 1.0
    name: str = "el-tetris"

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        with Timer() as t:
            answers, native = {}, {}
            for key, q in questions.items():
                if key == "action" and isinstance(q, Choice):
                    opts = options_from_state(state)
                    scores = tetris_action_scores(opts) if opts else np.zeros(0)
                    answers[key] = choice_answer([o.id for o in opts],
                                                 softmax(scores.tolist(), self.temperature))
                    native[key] = True
                else:
                    answers[key], native[key] = neutral_answer(q, state), False
        return DecisionResult(answers, self.name, t.ms, {"native": native})
