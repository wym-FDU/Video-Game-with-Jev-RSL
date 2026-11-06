"""Game protocol shared by all games and engines (see DESIGN.md section 3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class Option:
    id: str                 # stable id used in Choice answers
    label: str              # human readable (shown to LLMs / UI)
    payload: Any = None     # game-specific: afterstate, placement tuple, ...


@dataclass
class StepInfo:
    applied: bool                   # was the chosen option actually executed?
    reward: float                   # native score delta for the mover
    info: dict[str, Any] = field(default_factory=dict)
    # e.g. {"reason": "deadline_missed" | "locked_before_answer" | "path_blocked",
    #       "rows_fallen": 3, "sim_time_ms": 1234.5}


class GameSession(Protocol):
    done: bool
    score: float
    to_move: int

    def legal_options(self) -> list[Option]: ...
    def observation(self) -> dict: ...
    def step(self, option_id: str | None, latency_ms: float) -> StepInfo: ...
