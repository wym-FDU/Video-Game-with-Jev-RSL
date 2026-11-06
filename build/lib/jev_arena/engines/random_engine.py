"""Uniform random baseline for any game, plus neutral-answer helpers.

Choice: uniform over the question's option ids (falls back to
``state["options"]`` ids when the question lists none); the sampled id is the
choice. Noul: 0.5. Score: uniform over levels. ``meta["native"]`` maps each
question key to whether the engine answered it natively (random Choice = True,
Noul / Score = False).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Mapping

from ..jev import (Answer, Choice, ChoiceAnswer, DecisionResult, Noul, NoulAnswer, Question,
                   Score, Timer, score_answer)


def neutral_answer(q: Question, state: dict | None = None) -> Answer:
    """Uninformative answer for any question type (uniform / 0.5)."""
    if isinstance(q, Choice):
        ids = list(q.options) or [o["id"] for o in (state or {}).get("options", [])]
        p = 1.0 / len(ids) if ids else 0.0
        return ChoiceAnswer(ids[0] if ids else None, {i: p for i in ids}, 1.0 if len(ids) == 1 else 0.0)
    if isinstance(q, Score):
        return score_answer(q.levels, [1.0 / len(q.levels)] * len(q.levels))
    if isinstance(q, Noul):
        return NoulAnswer(0.5)
    raise TypeError(f"unknown question type {type(q).__name__}")


@dataclass
class RandomEngine:
    seed: int = 0
    name: str = "random"
    rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        with Timer() as t:
            answers: dict[str, Answer] = {}
            native: dict[str, bool] = {}
            for key, q in questions.items():
                ans = neutral_answer(q, state)
                if isinstance(ans, ChoiceAnswer) and ans.probabilities:
                    ans.choice = self.rng.choice(list(ans.probabilities))
                answers[key] = ans
                native[key] = isinstance(q, Choice)
        return DecisionResult(answers, self.name, t.ms, {"native": native})
