"""Prompt rendering for LLM System-Two engines (Tetris, Backgammon).

A prompt is ``Prompt(system, user, option_ids, truncated)``. ``system`` is
static per (game, style) so its KV cache can be reused across decisions;
``user`` holds the position and the numbered option list.

Options are numbered 1..n in the order given in ``state["options"]`` (the
LLM engine passes a per-state seeded shuffle to control position bias). If
n > max_options only the first ``max_options`` are shown and ``truncated``
records how many were dropped. This is a real limitation (the best move may be
hidden, mostly backgammon doubles); options are deliberately NOT pre-ranked,
since any heuristic ordering would leak System-Two knowledge into the LLM's
answer.

Answer styles: ``"index"`` (reply with the option number only) and ``"json"``
(reply ``{"choice": <number>, "reason": "<short>"}``, the free-text interface
measured in experiment E7).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..games.tetris import ROTATIONS

STYLES = ("index", "json")
DEFAULT_MAX_OPTIONS = 40


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    option_ids: list[str]       # option number k (1-based) -> option_ids[k-1]
    truncated: int              # options not shown (0 = complete list)


def _answer_rule(style: str) -> str:
    if style == "index":
        return "Answer with the option number only (digits, nothing else)."
    if style == "json":
        return ('Answer with a single JSON object and nothing else: '
                '{"choice": <option number>, "reason": "<at most 12 words>"}.')
    raise ValueError(f"unknown answer style {style!r}; expected one of {STYLES}")


TETRIS_RULES = """You play Tetris on a 10-wide, 20-high board.
Board rows are printed top to bottom; '#' is a filled cell, '.' is empty; columns are numbered 0-9 left to right.
Each turn you choose where the current piece lands: a rotation and the leftmost column it occupies. The piece is then hard-dropped straight down until it rests.
A completely filled row is cleared and the rows above fall down. The game ends when the stack reaches the top.
Objective: clear as many lines as possible and survive. Avoid creating holes (empty cells covered by filled cells), keep the stack low and flat, and avoid deep wells except for an I piece."""

BACKGAMMON_RULES = """You play backgammon as X. The board is shown from your view: X moves from point 24 down to point 1 and bears off from points 1-6; O moves the other way.
Cells show owner and checker count (X3 = three of your checkers, O2 = two opponent checkers, . = empty). A single checker is a blot; landing on an opponent blot hits it (marked *) and sends it to the bar.
Checkers on the bar must re-enter first. You may bear off only when all 15 of your checkers are in your home board (points 1-6). Every legal move is listed in standard notation (24/18 = from point 24 to point 18, (2) = twice).
Objective: win the game by bearing off all your checkers first. Make points, build primes, avoid leaving blots where they can be hit, hit opponent blots when safe, and race when ahead in the pip count."""


def system_prompt(game: str, style: str = "index") -> str:
    rules = {"tetris": TETRIS_RULES, "backgammon": BACKGAMMON_RULES}[game]
    return f"{rules}\nYou will be given the position and a numbered list of legal options.\n{_answer_rule(style)}"


def _numbered(options: Sequence[Mapping], max_options: int) -> tuple[list[str], list[str], int]:
    shown = list(options[:max_options])
    lines = [f"{k}. {o['label']}" for k, o in enumerate(shown, 1)]
    return lines, [o["id"] for o in shown], len(options) - len(shown)


def _trunc_note(n_shown: int, truncated: int) -> list[str]:
    return [f"(only {n_shown} of the {n_shown + truncated} legal options are listed)"] if truncated else []


def _final_line(style: str, n: int) -> str:
    return (f"Answer with a number from 1 to {n}." if style == "index"
            else f'Answer with JSON {{"choice": <1-{n}>, "reason": "..."}}.')


def _piece_shape(piece: str, rot: int) -> list[str]:
    cells = ROTATIONS[piece][rot]
    xs, ys = [x for x, _ in cells], [y for _, y in cells]
    x0, y0 = min(xs), min(ys)
    grid = [["."] * (max(xs) - x0 + 1) for _ in range(max(ys) - y0 + 1)]
    for x, y in cells:
        grid[y - y0][x - x0] = "#"
    return ["".join(r) for r in grid]


def render_tetris(state: Mapping, style: str = "index", max_options: int = DEFAULT_MAX_OPTIONS) -> Prompt:
    piece, opts = state["current"], state["options"]
    rots = sorted({int(o["id"][1:o["id"].index("x")]) for o in opts})
    shapes: list[str] = []
    for r in rots:
        shapes.append(f"rotation {r}:")
        shapes.extend("  " + s for s in _piece_shape(piece, r))
    hidden = [h for h in state.get("hidden", []) if "#" in h]
    lines, ids, trunc = _numbered(opts, max_options)
    user = "\n".join(
        ["Board (top row first):", "   0123456789"]
        + [f"{20 - i:>2} {row}" for i, row in enumerate(state["board"])]
        + ([f"Cells above the visible board: {len(hidden)} rows occupied."] if hidden else [])
        + [f"Column heights: {' '.join(map(str, state['heights']))}",
           f"Current piece: {piece}. Next piece: {state['preview']}.",
           f"Level {state['level']}, gravity {state['gravity_ms']:.0f} ms per row, "
           f"lines cleared so far {state['lines']}.",
           f"Shapes of the {piece} piece ('#' = block; leftmost column = column of its leftmost block):"]
        + shapes
        + ["Options:"] + lines + _trunc_note(len(ids), trunc) + [_final_line(style, len(ids))])
    return Prompt(system_prompt("tetris", style), user, ids, trunc)


def render_backgammon(state: Mapping, style: str = "index", max_options: int = DEFAULT_MAX_OPTIONS) -> Prompt:
    d = state["dice"]
    lines, ids, trunc = _numbered(state["options"], max_options)
    user = "\n".join(
        ["Position:", state["ascii"],
         f"Dice: {d[0]} and {d[1]}" + (" (doubles: four moves)" if d[0] == d[1] else "") + ".",
         f"Pip count: you (X) {state['pip_mover']}, opponent (O) {state['pip_opp']} (lower is better).",
         "Legal moves:"] + lines + _trunc_note(len(ids), trunc) + [_final_line(style, len(ids))])
    return Prompt(system_prompt("backgammon", style), user, ids, trunc)


def render(state: Mapping, style: str = "index", max_options: int = DEFAULT_MAX_OPTIONS) -> Prompt:
    fn = {"tetris": render_tetris, "backgammon": render_backgammon}.get(state.get("game"))
    if fn is None:
        raise ValueError(f"no prompt renderer for game {state.get('game')!r}")
    return fn(state, style, max_options)
