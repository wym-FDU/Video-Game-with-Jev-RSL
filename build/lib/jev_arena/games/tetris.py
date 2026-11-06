"""Real-time Tetris (DESIGN.md section 3).

Board: 10 columns x 22 rows (20 visible + 2 hidden spawn rows), stored
bottom-up as a list of 10-bit row masks (bit c = column c, row 0 = floor).
Pieces use SRS rotation states inside their bounding box; a piece position is
``(rot, bx, by)`` with ``bx`` the box's left column and ``by`` the board row of
the box's top line (cell ``(cx, cy)`` -> column ``bx+cx``, row ``by-cy``).

Decisions are placements ``"r{rot}x{col}"`` (``col`` = leftmost occupied
column) reachable by rotate + shift at spawn height + hard drop, deduplicated
by resulting cells and then by resulting board (two different cell sets can
leave the same board after a line clear; the first id is kept). In real-time mode the decision latency is charged to a
simulated gravity clock before the placement is executed input by input.

Engine convention: harnesses put the live session into the state dict as
``state["_session"]`` (never serialised). Engines call
:func:`options_from_state`, which uses the session's cached options (with
:class:`Placement` payloads) when present and otherwise rebuilds them from the
serialised ``state["rows"]`` / ``state["current"]``.
"""
from __future__ import annotations

import math
import random
from collections import Counter, deque
from typing import Any, NamedTuple, Sequence

from ..jev import Choice, Noul, Score, Timer
from .base import Option, StepInfo

W, H, VISIBLE = 10, 22, 20
FULL = (1 << W) - 1
PIECES = "IJLOSTZ"
SPAWN_X, SPAWN_Y = 3, 21
_OFF = 3                                    # bx index offset (bx >= -3)
_EPS = 1e-6                                 # ms tolerance: g is not exact in binary

# NES frames per row at 60 fps, levels 0..29 (29+ = 1 frame).
GRAVITY_FRAMES = (48, 43, 38, 33, 28, 23, 18, 13, 8, 6, 5, 5, 5, 4, 4, 4,
                  3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1)
GRAVITY_MS = tuple(f * 1000.0 / 60.0 for f in GRAVITY_FRAMES)
LINE_POINTS = (0, 40, 100, 300, 1200)
HEALTH_LEVELS = ("critical", "poor", "ok", "good", "excellent")
DANGER_STATEMENT = "The game will top out within the next 30 pieces."
ACTION_INSTRUCTIONS = ("Choose the placement (rotation, leftmost column) for the "
                       "current Tetris piece; it is hard-dropped. Maximise cleared "
                       "lines and survival.")
HEALTH_INSTRUCTIONS = "Rate the health of the current stack."


def gravity_ms(level: int) -> float:
    return GRAVITY_MS[min(max(level, 0), len(GRAVITY_MS) - 1)]


# ------------------------------------------------------------ piece tables

_BASE = {   # SRS spawn state, (cx, cy) with cy downward, box size
    "I": (((0, 1), (1, 1), (2, 1), (3, 1)), 4),
    "O": (((1, 0), (2, 0), (1, 1), (2, 1)), 4),
    "T": (((1, 0), (0, 1), (1, 1), (2, 1)), 3),
    "S": (((1, 0), (2, 0), (0, 1), (1, 1)), 3),
    "Z": (((0, 0), (1, 0), (1, 1), (2, 1)), 3),
    "J": (((0, 0), (0, 1), (1, 1), (2, 1)), 3),
    "L": (((2, 0), (0, 1), (1, 1), (2, 1)), 3),
}


def _rotations(p: str) -> tuple[tuple[tuple[int, int], ...], ...]:
    cells, n = _BASE[p]
    states = [tuple(sorted(cells))]
    for _ in range(3):
        prev = states[-1] if p != "O" else states[0]     # O never changes
        states.append(prev if p == "O" else
                      tuple(sorted((n - 1 - y, x) for x, y in prev)))
    return tuple(states)


ROTATIONS = {p: _rotations(p) for p in PIECES}

# MASKS[p][r][bx+_OFF] -> ((cy, row_mask, n_cells), ...) or None (out of bounds)
MASKS: dict[str, list[list[tuple | None]]] = {}
LOW: dict[str, list[tuple[tuple[int, int], ...]]] = {}     # (cx, lowest cy) per column
CY_RANGE: dict[str, list[tuple[int, int]]] = {}            # (min cy, max cy)
MIN_CX: dict[str, list[int]] = {}
for _p in PIECES:
    MASKS[_p], LOW[_p], CY_RANGE[_p], MIN_CX[_p] = [], [], [], []
    for _cells in ROTATIONS[_p]:
        _cys = sorted({y for _, y in _cells})
        _rowbits = {y: sum(1 << x for x, yy in _cells if yy == y) for y in _cys}
        _tbl = []
        for _bx in range(-_OFF, W):
            if min(x for x, _ in _cells) + _bx < 0 or max(x for x, _ in _cells) + _bx >= W:
                _tbl.append(None)
            else:
                _tbl.append(tuple((y, (_rowbits[y] << _bx) if _bx >= 0 else (_rowbits[y] >> -_bx),
                                   _rowbits[y].bit_count()) for y in _cys))
        MASKS[_p].append(_tbl)
        _cols = sorted({x for x, _ in _cells})
        LOW[_p].append(tuple((x, max(y for xx, y in _cells if xx == x)) for x in _cols))
        CY_RANGE[_p].append((_cys[0], _cys[-1]))
        MIN_CX[_p].append(_cols[0])

ROT_SEQ = ((), (1,), (1, 1), (-1,))   # inputs to reach rotation r from spawn
KICKS = (0, -1, 1)                    # simple horizontal kicks


def _label(p: str, r: int, col: int) -> str:
    return f"{p} rotation {r}, leftmost column {col}"


# Board-independent candidate list (used when the spawn area is empty): one
# entry per distinct (shape, leftmost column), first (rot, bx) in id order.
CANDIDATES: dict[str, list[tuple[int, int, int, tuple, str, str]]] = {}
for _p in PIECES:
    _seen, _lst = set(), []
    for _r, _cells in enumerate(ROTATIONS[_p]):
        _mx, _my = min(x for x, _ in _cells), min(y for _, y in _cells)
        _norm = frozenset((x - _mx, y - _my) for x, y in _cells)
        for _bx in range(-_OFF, W):
            if MASKS[_p][_r][_bx + _OFF] is None or (_norm, _bx + _mx) in _seen:
                continue
            _seen.add((_norm, _bx + _mx))
            _lst.append((_r, _bx, _bx + _mx, LOW[_p][_r], f"r{_r}x{_bx + _mx}",
                         _label(_p, _r, _bx + _mx)))
    CANDIDATES[_p] = _lst


# ------------------------------------------------------------ board helpers

class Placement(NamedTuple):
    """Afterstate of one placement (Option.payload)."""
    id: str
    rot: int
    bx: int
    by: int
    col: int
    rows: tuple[int, ...]      # board after line clears, bottom-up masks
    lines: int
    eroded: int                # lines cleared * piece cells removed (Dellacherie)
    landing: float             # 1-based row of the piece centre
    topout: bool               # piece locked entirely in the hidden rows


def _collides(rows: Sequence[int], masks: tuple, by: int) -> bool:
    for cy, m, _ in masks:
        y = by - cy
        if y < 0 or rows[y] & m:
            return True
    return False


def _drop(rows: Sequence[int], masks: tuple, by: int) -> int:
    while not _collides(rows, masks, by - 1):
        by -= 1
    return by


def _try_rotate(rows: Sequence[int], p: str, r: int, bx: int, by: int,
                d: int) -> tuple[int, int] | None:
    nr = (r + d) & 3
    tbl = MASKS[p][nr]
    for k in KICKS:
        i = bx + k + _OFF
        if 0 <= i < len(tbl) and tbl[i] is not None and not _collides(rows, tbl[i], by):
            return nr, bx + k
    return None


def _cells_key(masks: tuple, by: int) -> tuple:
    return tuple(sorted((by - cy, m) for cy, m, _ in masks))


def _place(rows: Sequence[int], p: str, r: int, bx: int, by: int) -> tuple:
    """Lock piece -> (rows_after, lines, eroded, landing, topout)."""
    masks = MASKS[p][r][bx + _OFF]
    new = list(rows)
    full = []
    for cy, m, _ in masks:
        y = by - cy
        new[y] |= m
        if new[y] == FULL:
            full.append(cy)
    cmin, cmax = CY_RANGE[p][r]
    ymin = by - cmax
    lines = len(full)
    eroded = 0
    if lines:
        eroded = lines * sum(n for cy, _, n in masks if cy in full)
        new = [row for row in new if row != FULL]
        new.extend([0] * lines)
    return tuple(new), lines, eroded, (ymin + by - cmin) / 2 + 1, ymin >= VISIBLE


def column_heights(rows: Sequence[int]) -> list[int]:
    h = [0] * W
    seen = 0
    for y in range(len(rows) - 1, -1, -1):
        new = rows[y] & ~seen
        if new:
            seen |= new
            for c in range(W):
                if new >> c & 1:
                    h[c] = y + 1
            if seen == FULL:
                break
    return h


def _dedup_cleared(out: list[Placement]) -> list[Placement]:
    """Drop later placements whose board equals an earlier one. Only clears can
    collide: without a clear the board is ``rows | cells`` (cells distinct), and
    a clear changes the filled-cell count, so a clear never equals a non-clear."""
    seen: set = set()
    keep = []
    for pl in out:
        if pl.lines:
            if pl.rows in seen:
                continue
            seen.add(pl.rows)
        keep.append(pl)
    return keep


def enumerate_placements(rows: Sequence[int], piece: str) -> list[Placement]:
    """All distinct hard-drop placements reachable from spawn ([] = top-out)."""
    out = []
    n_clear = 0
    if not (rows[18] | rows[19] | rows[20] | rows[21]):
        # spawn area empty: every in-bounds placement is reachable and the
        # straight drop lands on the column heights.
        h = column_heights(rows)
        for r, bx, col, low, pid, _ in CANDIDATES[piece]:
            by = max(h[bx + cx] + cy for cx, cy in low)
            pl = Placement(pid, r, bx, by, col, *_place(rows, piece, r, bx, by))
            n_clear += pl.lines > 0
            out.append(pl)
        return _dedup_cleared(out) if n_clear > 1 else out
    tbl0 = MASKS[piece][0]
    if _collides(rows, tbl0[SPAWN_X + _OFF], SPAWN_Y):
        return out
    seen = set()
    for r in range(4):
        st: tuple[int, int] | None = (0, SPAWN_X)
        for d in ROT_SEQ[r]:
            st = _try_rotate(rows, piece, st[0], st[1], SPAWN_Y, d)
            if st is None:
                break
        if st is None:
            continue
        tbl = MASKS[piece][r]
        lo = hi = st[1]
        while lo - 1 + _OFF >= 0 and tbl[lo - 1 + _OFF] is not None \
                and not _collides(rows, tbl[lo - 1 + _OFF], SPAWN_Y):
            lo -= 1
        while hi + 1 < W and tbl[hi + 1 + _OFF] is not None \
                and not _collides(rows, tbl[hi + 1 + _OFF], SPAWN_Y):
            hi += 1
        for bx in range(lo, hi + 1):
            masks = tbl[bx + _OFF]
            by = _drop(rows, masks, SPAWN_Y)
            key = _cells_key(masks, by)
            if key in seen:
                continue
            seen.add(key)
            col = bx + MIN_CX[piece][r]
            pl = Placement(f"r{r}x{col}", r, bx, by, col, *_place(rows, piece, r, bx, by))
            n_clear += pl.lines > 0
            out.append(pl)
    return _dedup_cleared(out) if n_clear > 1 else out


def rows_from_strings(lines: Sequence[str]) -> list[int]:
    """Board from strings top->bottom ('#'/'X' filled), bottom-aligned, padded to H."""
    rows = [sum(1 << c for c, ch in enumerate(s) if ch in "#X") for s in reversed(lines)]
    return (rows + [0] * H)[:H]


_ROW_STR = ["".join("#" if m >> c & 1 else "." for c in range(W)) for m in range(1 << W)]


def board_strings(rows: Sequence[int], top: int = VISIBLE) -> list[str]:
    return [_ROW_STR[rows[y]] for y in range(top - 1, -1, -1)]


def options_from_state(state: dict) -> list[Option]:
    """Options with payloads: from state['_session'] if it is still at this
    state (same piece count, current piece and board), else rebuilt."""
    sess = state.get("_session")
    if sess is not None and not sess.done and sess.pieces == state.get("pieces") \
            and sess.current == state["current"] and sess.rows == state["rows"]:
        return sess.legal_options()
    p = state["current"]
    return [Option(pl.id, _label(p, pl.rot, pl.col), pl)
            for pl in enumerate_placements(state["rows"], p)]


# ------------------------------------------------------------------ session

class TetrisSession:
    """One seeded Tetris game implementing ``GameSession``.

    Real-time clock: gravity tick k fires at ``k * g`` ms after spawn (a tick
    and an input at the same instant: the tick first); input i lands at
    ``latency + i * input_ms``. Lock delay starts when the piece touches the
    ground (by gravity or by a shift/rotation onto a ledge), is not reset by
    moves along the ground, and restarts only when the piece leaves it. A
    non-finite latency (inf / NaN) is an answer that never arrived. Turn-based
    mode ignores latency and input time.

    ``step().info["executed"]`` is the id of the option whose board equals the
    board after the move, or ``None`` when the piece locked somewhere no option
    reaches (e.g. under an overhang); ``info["rows_after"]`` is that board.
    """

    to_move = 0

    def __init__(self, seed: int, level: int = 0, realtime: bool = True,
                 progressive: bool = False, max_pieces: int = 500,
                 input_ms: float = 16.7, lock_delay_ms: float = 500.0):
        self.seed, self.start_level = seed, level
        self.realtime, self.progressive = realtime, progressive
        self.max_pieces, self.input_ms, self.lock_delay_ms = max_pieces, input_ms, lock_delay_ms
        self.rng = random.Random(seed)
        self.rows: list[int] = [0] * H
        self.queue: deque[str] = deque()
        self.history: list[str] = []
        self.done = self.topped_out = False
        self.score = 0.0
        self.lines = self.points = self.pieces = 0
        self.sim_time_ms = 0.0
        self._spawn()

    # -- clock / level
    @property
    def level(self) -> int:
        return min(self.start_level + self.lines // 10, 29) if self.progressive else self.start_level

    @property
    def gravity_ms(self) -> float:
        return gravity_ms(self.level)

    @property
    def time_to_lock_ms(self) -> float:
        """Deadline from spawn: time until the piece locks if no input is given."""
        return 0.0 if self.done else self.drop_rows * self.gravity_ms + self.lock_delay_ms

    # -- pieces
    def _spawn(self) -> None:
        while len(self.queue) < 2:
            bag = list(PIECES)
            self.rng.shuffle(bag)
            self.queue.extend(bag)
        self.current = self.queue.popleft()
        self.preview = self.queue[0]
        self.history.append(self.current)
        self._reset_piece()

    def _reset_piece(self) -> None:
        self._options: list[Option] | None = None
        self._by_id: dict[str, Option] = {}
        spawn = MASKS[self.current][0][SPAWN_X + _OFF]
        if _collides(self.rows, spawn, SPAWN_Y):
            self.done = self.topped_out = True
            self.drop_rows, self.rest_y = 0, SPAWN_Y
            return
        self.rest_y = _drop(self.rows, spawn, SPAWN_Y)
        self.drop_rows = SPAWN_Y - self.rest_y

    def load_board(self, rows: Sequence[int], current: str | None = None) -> None:
        """Replace the board (and optionally the current piece) -- tests / tools."""
        self.rows = (list(rows) + [0] * H)[:H]
        if current is not None:
            self.current = current
        self.done = self.topped_out = False
        self._reset_piece()

    # -- GameSession
    def legal_options(self) -> list[Option]:
        if self.done:
            return []
        if self._options is None:
            p = self.current
            self._options = [Option(pl.id, _label(p, pl.rot, pl.col), pl)
                             for pl in enumerate_placements(self.rows, p)]
            self._by_id = {o.id: o for o in self._options}
        return self._options

    def observation(self) -> dict:
        rows = self.rows
        return {
            "game": "tetris",
            "board": board_strings(rows),
            "hidden": [_ROW_STR[rows[y]] for y in range(H - 1, VISIBLE - 1, -1)],
            "rows": list(rows),
            "heights": column_heights(rows),
            "current": self.current,
            "preview": self.preview,
            "level": self.level,
            "gravity_ms": self.gravity_ms,
            "lines": self.lines,
            "points": self.points,
            "pieces": self.pieces,
            "max_pieces": self.max_pieces,
            "realtime": self.realtime,
            "input_ms": self.input_ms,
            "lock_delay_ms": self.lock_delay_ms,
            "drop_rows": self.drop_rows,
            "time_to_lock_ms": self.time_to_lock_ms,
            "sim_time_ms": self.sim_time_ms,
            "done": self.done,
            "options": [{"id": o.id, "label": o.label} for o in self.legal_options()],
        }

    def step(self, option_id: str | None, latency_ms: float) -> StepInfo:
        if self.done:
            raise RuntimeError("step() on a finished Tetris session")
        self.legal_options()
        target = self._by_id.get(option_id) if option_id is not None else None
        miss = "deadline_missed" if option_id is None else "invalid_option"
        p, level = self.current, self.level
        rows_fallen, n_inputs, t = 0, 0, 0.0
        if not self.realtime:
            if target is not None:
                pl, reason = target.payload, "executed"
            else:
                pl, reason = self._lock(0, SPAWN_X, self.rest_y), miss
        else:
            pl, reason, rows_fallen, n_inputs, t = self._realtime(target, miss, latency_ms)
        applied = target is not None and pl.rows == target.payload.rows and \
            reason in ("executed", "path_blocked")
        if reason == "path_blocked" and applied:
            reason = "executed"
        executed = target.id if applied else self._executed_id(pl)

        self.rows = list(pl.rows)
        self.lines += pl.lines
        self.score = float(self.lines)
        pts = LINE_POINTS[pl.lines] * (level + 1)
        self.points += pts
        self.pieces += 1
        self.sim_time_ms += t
        if pl.topout:
            self.done = self.topped_out = True
        elif self.pieces >= self.max_pieces:
            self.done = True
        else:
            self._spawn()
        return StepInfo(applied, float(pl.lines), {
            "reason": reason, "rows_fallen": rows_fallen, "executed": executed,
            "target": option_id, "piece": p, "inputs": n_inputs,
            "piece_time_ms": t, "sim_time_ms": self.sim_time_ms,
            "lines": pl.lines, "points": pts, "level": level,
            "topped_out": self.topped_out, "rows_after": pl.rows})

    # -- internals
    def _lock(self, r: int, bx: int, by: int) -> Placement:
        p = self.current
        return Placement("", r, bx, by, bx + MIN_CX[p][r], *_place(self.rows, p, r, bx, by))

    def _executed_id(self, pl: Placement) -> str | None:
        for o in self._options or ():
            if o.payload.rows == pl.rows:
                return o.id
        return None

    def _realtime(self, target: Option | None, miss: str, latency_ms: float):
        """Charge latency to gravity, then execute inputs -> (pl, reason, fallen, inputs, t)."""
        rows, p, g, lock = self.rows, self.current, self.gravity_ms, self.lock_delay_ms
        L = float(latency_ms)
        L = max(0.0, L) if math.isfinite(L) else math.inf
        t_rest = self.drop_rows * g
        fallen = self.drop_rows if L >= t_rest - _EPS else int(L / g + 1e-9)
        if fallen == self.drop_rows and L - t_rest > lock:
            return self._lock(0, SPAWN_X, self.rest_y), "locked_before_answer", fallen, 0, t_rest + lock
        if target is None:
            return self._lock(0, SPAWN_X, self.rest_y), miss, fallen, 0, L

        goal = target.payload
        r, bx, by = 0, SPAWN_X, SPAWN_Y - fallen
        # invariant: rest_since is not None <=> the piece is on the ground
        rest_since = t_rest if fallen == self.drop_rows else None
        k = fallen + 1                       # index of the next gravity tick
        rot_inputs = list(ROT_SEQ[goal.rot])
        t, n_inputs, reason = L, 0, "executed"
        while True:
            if rot_inputs:
                d, is_rot = rot_inputs.pop(0), True
            elif bx != goal.bx:
                d, is_rot = (1 if goal.bx > bx else -1), False
            else:
                break
            t_in = t + self.input_ms
            masks = MASKS[p][r][bx + _OFF]
            while True:          # gravity ticks / lock delay until the input lands
                tick = k * g
                if rest_since is not None and rest_since + lock + _EPS < min(tick, t_in):
                    return (self._lock(r, bx, by), "locked_during_input", fallen, n_inputs,
                            rest_since + lock)
                if tick > t_in + _EPS:
                    break
                if rest_since is None:
                    by -= 1
                    if _collides(rows, masks, by - 1):
                        rest_since = tick
                k += 1
            t = t_in
            if is_rot:
                st = _try_rotate(rows, p, r, bx, by, d)
            else:
                i = bx + d + _OFF
                m = MASKS[p][r][i] if 0 <= i < len(MASKS[p][r]) else None
                st = (r, bx + d) if m is not None and not _collides(rows, m, by) else None
            if st is None:
                reason = "path_blocked"
                break
            r, bx = st
            n_inputs += 1
            if not _collides(rows, MASKS[p][r][bx + _OFF], by - 1):
                rest_since = None
            elif rest_since is None:
                rest_since = t_in
        by = _drop(rows, MASKS[p][r][bx + _OFF], by)
        if (r, bx, by) == (goal.rot, goal.bx, goal.by):
            return goal, reason, fallen, n_inputs, t
        pl = self._lock(r, bx, by)
        if reason == "executed" and pl.rows != goal.rows:
            reason = "path_diverted"
        return pl, reason, fallen, n_inputs, t


# ------------------------------------------------------------------ runner

def tetris_questions(obs: dict, keys: Sequence[str] = ("action", "danger", "health")) -> dict:
    qs: dict[str, Any] = {}
    if "action" in keys:
        qs["action"] = Choice(ACTION_INSTRUCTIONS, {o["id"]: o["label"] for o in obs["options"]})
    if "danger" in keys:
        qs["danger"] = Noul(DANGER_STATEMENT)
    if "health" in keys:
        qs["health"] = Score(HEALTH_INSTRUCTIONS, HEALTH_LEVELS)
    return qs


def play_episode(engine, seed: int, questions: Sequence[str] = ("action", "danger", "health"),
                 **session_kwargs) -> dict:
    """Play one episode; latency = measured decide() time or meta['sim_latency_ms']."""
    s = TetrisSession(seed, **session_kwargs)
    latencies: list[float] = []
    reasons: Counter = Counter()
    while not s.done:
        state = s.observation()
        qs = tetris_questions(state, questions)
        state["_session"] = s
        with Timer() as tm:
            res = engine.decide(state, qs)
        lat = float(res.meta.get("sim_latency_ms", tm.ms))
        info = s.step(res.choice("action") if "action" in res.answers else None, lat)
        latencies.append(lat)
        reasons[info.info["reason"]] += 1
    return {"seed": seed, "engine": getattr(engine, "name", type(engine).__name__),
            "lines": s.lines, "pieces": s.pieces, "points": s.points,
            "latencies": latencies, "reasons": reasons, "topped_out": s.topped_out,
            "sim_time_ms": s.sim_time_ms}
