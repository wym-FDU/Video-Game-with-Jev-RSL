"""Typed System-One decision contract (Jev-style).

A decision request is ``state`` (JSON-serialisable dict) plus named typed
questions. Every engine (local Jev network, lookahead search, local LLM, or a
remote /v1/systemone endpoint) answers with the same typed result, so game
code never parses free text and can compare engines one-to-one.

Primitives
----------
Choice  pick one id from a fixed option set   -> choice, probabilities, confidence
Score   position on an ordered level scale    -> score, probabilities, confidence
Noul    probability that a statement is true  -> noul in [0, 1]

``confidence`` is the concentration of the distribution
(1 - normalised entropy). It describes shape, not accuracy.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, Union, runtime_checkable


# ---------------------------------------------------------------- questions

@dataclass(frozen=True)
class Choice:
    instructions: str
    options: Mapping[str, str]          # option id -> human readable label
    type: str = "choice"


@dataclass(frozen=True)
class Score:
    instructions: str
    levels: Sequence[str]               # ordered, index 0 = lowest
    type: str = "score"


@dataclass(frozen=True)
class Noul:
    statement: str
    type: str = "noul"


Question = Union[Choice, Score, Noul]


# ------------------------------------------------------------------ answers

@dataclass
class ChoiceAnswer:
    choice: str | None
    probabilities: dict[str, float]
    confidence: float
    type: str = "choice"


@dataclass
class ScoreAnswer:
    score: float                        # probability-weighted level index
    probabilities: dict[str, float]
    confidence: float
    type: str = "score"


@dataclass
class NoulAnswer:
    noul: float
    type: str = "noul"


Answer = Union[ChoiceAnswer, ScoreAnswer, NoulAnswer]


@dataclass
class DecisionResult:
    answers: dict[str, Answer]
    engine: str
    latency_ms: float                   # measured wall-clock of the decide call
    meta: dict[str, Any] = field(default_factory=dict)
    # meta may carry e.g. {"parse_ok": False, "fallback": True, "raw": "..."}

    def choice(self, key: str = "action") -> str | None:
        ans = self.answers[key]
        assert isinstance(ans, ChoiceAnswer)
        return ans.choice


@runtime_checkable
class DecisionEngine(Protocol):
    name: str

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult: ...


# ------------------------------------------------------------------ helpers

def normalised_confidence(probs: Sequence[float]) -> float:
    """1 - H(p)/log(n). 1.0 = one-hot, 0.0 = uniform. n == 1 -> 1.0."""
    n = len(probs)
    if n <= 1:
        return 1.0
    h = -sum(p * math.log(p) for p in probs if p > 0)
    return max(0.0, min(1.0, 1.0 - h / math.log(n)))


def softmax(xs: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not xs:
        return []
    t = max(temperature, 1e-9)
    m = max(xs)
    es = [math.exp((x - m) / t) for x in xs]
    s = sum(es)
    return [e / s for e in es]


def choice_answer(ids: Sequence[str], probs: Sequence[float]) -> ChoiceAnswer:
    """Build a ChoiceAnswer; argmax ties resolve to the first id (stable)."""
    if not ids:
        return ChoiceAnswer(None, {}, 0.0)
    best = max(range(len(ids)), key=lambda i: probs[i])
    return ChoiceAnswer(ids[best], dict(zip(ids, map(float, probs))),
                        normalised_confidence(probs))


def score_answer(levels: Sequence[str], probs: Sequence[float]) -> ScoreAnswer:
    return ScoreAnswer(sum(i * p for i, p in enumerate(probs)),
                       dict(zip(levels, map(float, probs))),
                       normalised_confidence(probs))


def top2_margin(ans: ChoiceAnswer) -> float:
    ps = sorted(ans.probabilities.values(), reverse=True)
    return ps[0] - (ps[1] if len(ps) > 1 else 0.0)


class Timer:
    """with Timer() as t: ...; t.ms"""

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = (time.perf_counter() - self._t) * 1000.0
        return False
