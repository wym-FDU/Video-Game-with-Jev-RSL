"""Backgammon rules engine with a blitz move clock (DESIGN.md section 3).

Position encoding (always from the perspective of the side to move, "mover")
---------------------------------------------------------------------------
A position is a tuple of 28 ints::

    pos[0]       mover's checkers on the bar            (>= 0)
    pos[1..24]   point i from the mover's view, signed: +n mover, -n opponent
                 (mover travels 24 -> 1 and bears off below point 1;
                 the opponent's point j is the mover's point 25 - j)
    pos[25]      opponent's checkers on the bar         (>= 0)
    pos[26]      mover's checkers borne off
    pos[27]      opponent's checkers borne off

``flip(pos)`` swaps the perspective (an involution). Afterstates returned by
move generation are in the perspective of the player who just moved; the
session flips them before handing the turn over.

Moves are single-checker steps ``(src, dst, hit)`` with ``src = 25`` for the
bar and ``dst = 0`` for borne off. Option ids use standard notation, e.g.
``"24/18 13/11"``, ``"bar/22* 6/off"``, ``"8/5(2) 6/3(2)"``; ``"pass"`` when
no move is possible. One option per distinct afterstate.
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

from ..jev import Choice, Noul, Score, Timer
from .base import Option, StepInfo

Position = tuple  # tuple[int, ...] of length 28
Move = tuple      # (src, dst, hit)

BAR, OPP_BAR, OFF, OPP_OFF = 0, 25, 26, 27
N_CHECKERS = 15
PASS = "pass"
OUTCOME_LEVELS = ("lose_bg", "lose_gammon", "lose", "win", "win_gammon", "win_bg")

# 21 distinct rolls with their probabilities (doubles 1/36, others 2/36).
ROLLS: tuple[tuple[int, int, float], ...] = tuple(
    (a, b, (1.0 if a == b else 2.0) / 36.0) for a in range(1, 7) for b in range(a, 7))

_POINTS = range(1, 25)


def initial_position() -> Position:
    p = [0] * 28
    for pt, n in ((24, 2), (13, 5), (8, 3), (6, 5)):
        p[pt] = n
        p[25 - pt] = -n
    return tuple(p)


def flip(pos: Sequence[int]) -> Position:
    """Same position seen by the other player."""
    return (pos[25],) + tuple(-pos[i] for i in range(24, 0, -1)) + (pos[0], pos[27], pos[26])


def pip_counts(pos: Sequence[int]) -> tuple[int, int]:
    """(mover pips, opponent pips)."""
    pm = 25 * pos[BAR]
    po = 25 * pos[OPP_BAR]
    for i in _POINTS:
        v = pos[i]
        if v > 0:
            pm += v * i
        elif v < 0:
            po -= v * (25 - i)
    return pm, po


def checker_counts(pos: Sequence[int]) -> tuple[int, int]:
    """Total checkers (board + bar + off) per side; 15 each in a valid position."""
    m = pos[BAR] + pos[OFF] + sum(v for v in pos[1:25] if v > 0)
    o = pos[OPP_BAR] + pos[OPP_OFF] - sum(v for v in pos[1:25] if v < 0)
    return m, o


def is_race(pos: Sequence[int]) -> bool:
    """True when contact is over (no further hits possible)."""
    if pos[BAR] or pos[OPP_BAR]:
        return False
    rear = max((i for i in _POINTS if pos[i] > 0), default=0)
    front = min((i for i in _POINTS if pos[i] < 0), default=25)
    return rear < front


def win_points(after: Sequence[int]) -> int:
    """Points won by the player who just moved (0 if not yet a win)."""
    if after[OFF] < N_CHECKERS:
        return 0
    if after[OPP_OFF] > 0:
        return 1
    if after[OPP_BAR] > 0 or any(after[i] < 0 for i in range(1, 7)):
        return 3
    return 2


# ----------------------------------------------------------- move generation

def _single(pos: Position, d: int, max_src: int = 25) -> list[tuple[int, int, bool, Position]]:
    """All single-checker moves with die d (sources <= max_src)."""
    if pos[0]:
        if max_src < 25:
            return []
        t = 25 - d
        v = pos[t]
        if v < -1:
            return []
        l = list(pos)
        l[0] -= 1
        if v == -1:
            l[t] = 1
            l[25] += 1
        else:
            l[t] = v + 1
        return [(25, t, v == -1, tuple(l))]
    hi = 24
    while hi > 0 and pos[hi] <= 0:
        hi -= 1
    out = []
    for s in range(min(hi, max_src), 0, -1):
        if pos[s] <= 0:
            continue
        t = s - d
        if t > 0:
            v = pos[t]
            if v < -1:
                continue
            l = list(pos)
            l[s] -= 1
            if v == -1:
                l[t] = 1
                l[25] += 1
            else:
                l[t] = v + 1
            out.append((s, t, v == -1, tuple(l)))
        else:
            if hi > 6:
                break                      # cannot bear off; lower sources are no better
            if t < 0 and s != hi:
                continue                   # higher die only from the highest point
            l = list(pos)
            l[s] -= 1
            l[26] += 1
            out.append((s, 0, False, tuple(l)))
    return out


def _generate(pos: Position, d1: int, d2: int, with_moves: bool) -> dict[Position, tuple]:
    """Legal afterstates -> one move sequence reaching it (empty tuple if not tracked).

    Applies the max-dice and higher-die rules. Returns {} when no move is legal.
    """
    if d1 == d2:
        best: dict[Position, tuple] = {}
        depth_best = 0

        def rec(p: Position, depth: int, max_src: int, path: tuple) -> None:
            nonlocal best, depth_best
            nxt = _single(p, d1, max_src) if depth < 4 else []
            if not nxt:
                if depth > depth_best:
                    depth_best, best = depth, {}
                if depth == depth_best and depth and p not in best:
                    best[p] = path
                return
            for s, t, h, q in nxt:   # non-increasing sources: no permutation duplicates
                rec(q, depth + 1, s, path + ((s, t, h),) if with_moves else path)

        rec(pos, 0, 25, ())
        return best

    two: dict[Position, tuple] = {}
    one: dict[Position, tuple] = {}
    one_hi: dict[Position, tuple] = {}
    hi_die = max(d1, d2)
    for a, b in ((d1, d2), (d2, d1)):
        for s, t, h, p1 in _single(pos, a):
            seconds = _single(p1, b)
            if seconds:
                for s2, t2, h2, p2 in seconds:
                    if p2 not in two:
                        two[p2] = ((s, t, h), (s2, t2, h2)) if with_moves else ()
            elif not two:
                tgt = one_hi if a == hi_die else one
                if p1 not in tgt:
                    tgt[p1] = ((s, t, h),) if with_moves else ()
    return two or one_hi or one


def afterstates(pos: Position, d1: int, d2: int) -> list[Position]:
    """Distinct legal afterstates (mover perspective); [pos] if the mover must pass."""
    res = _generate(pos, d1, d2, False)
    return list(res) if res else [pos]


def _fmt_pt(x: int) -> str:
    return "bar" if x == 25 else ("off" if x == 0 else str(x))


def format_moves(moves: Iterable[Move]) -> tuple[str, tuple]:
    """Standard notation (chains merged when no hit in between) and a sort key."""
    ms = list(moves)
    merged = True
    while merged:
        merged = False
        for i, (s, t, h) in enumerate(ms):
            if h or t == 0:
                continue
            for j, (s2, t2, h2) in enumerate(ms):
                if j != i and s2 == t:
                    ms[i] = (s, t2, h2)
                    del ms[j]
                    merged = True
                    break
            if merged:
                break
    cnt = Counter(ms)
    order = sorted(cnt, key=lambda m: (-m[0], -m[1], m[2]))
    parts = [f"{_fmt_pt(s)}/{_fmt_pt(t)}{'*' if h else ''}" + (f"({cnt[(s, t, h)]})" if cnt[(s, t, h)] > 1 else "")
             for s, t, h in order]
    key = tuple(x for s, t, h in order for x in (-s, -t, h, -cnt[(s, t, h)]))
    return " ".join(parts), key


def legal_moves(pos: Position, d1: int, d2: int) -> list[tuple[str, Position]]:
    """[(move id, afterstate)] sorted canonically; [("pass", pos)] if no move."""
    res = _generate(pos, d1, d2, True)
    if not res:
        return [(PASS, pos)]
    rows = []
    for after, moves in res.items():
        mid, key = format_moves(moves)
        rows.append((key, mid, after))
    rows.sort(key=lambda r: r[0])
    return [(mid, after) for _, mid, after in rows]


_MOVES_CACHE: dict[tuple, tuple[tuple[str, Position], ...]] = {}
_MOVES_CACHE_MAX = 32


def legal_moves_cached(pos: Position, d1: int, d2: int) -> tuple[tuple[str, Position], ...]:
    """``legal_moves`` memoised on (pos, d1, d2) in a small process-local cache.

    The session fills it when it lists options, so engines rebuilding the
    options from the (JSON) observation get the afterstates for free.
    """
    key = (pos, d1, d2)
    r = _MOVES_CACHE.get(key)
    if r is None:
        if len(_MOVES_CACHE) >= _MOVES_CACHE_MAX:
            _MOVES_CACHE.clear()
        r = _MOVES_CACHE[key] = tuple(legal_moves(pos, d1, d2))
    return r


# ------------------------------------------------------------------ helpers

def position_from_observation(obs: Mapping[str, Any]) -> Position:
    return (int(obs["bar_mover"]),) + tuple(int(v) for v in obs["board"]) + (
        int(obs["bar_opp"]), int(obs["off_mover"]), int(obs["off_opp"]))


def render_ascii(pos: Sequence[int], dice: Sequence[int] | None = None, turn: int | None = None) -> str:
    """Compact board from the mover's view: X = side to move, O = opponent."""
    def cell(i: int) -> str:
        v = pos[i]
        return " ." if v == 0 else ("X" if v > 0 else "O") + str(abs(v))

    def row(points: Sequence[int]) -> str:
        return " ".join(f"{cell(i):>3}" for i in points[:6]) + " |" + " ".join(f"{cell(i):>3}" for i in points[6:])

    top, bot = list(range(13, 25)), list(range(12, 0, -1))
    pm, po = pip_counts(pos)
    head = "X to move"
    if dice:
        head += f", dice {dice[0]}-{dice[1]}"
    if turn is not None:
        head = f"turn {turn}: " + head
    return "\n".join([
        head,
        " " + " ".join(f"{i:>3}" for i in top[:6]) + " |" + " ".join(f"{i:>3}" for i in top[6:]),
        " " + row(top),
        " " + row(bot),
        " " + " ".join(f"{i:>3}" for i in bot[:6]) + " |" + " ".join(f"{i:>3}" for i in bot[6:]),
        f"bar X{pos[BAR]} O{pos[OPP_BAR]}  off X{pos[OFF]} O{pos[OPP_OFF]}  pips X{pm} O{po}",
        "X moves 24->1 and bears off from 1-6; O moves 1->24.",
    ])


def make_questions(options: Sequence[Option], heads: bool = True) -> dict:
    qs: dict[str, Any] = {"action": Choice("Choose the backgammon move (resulting position).",
                                           {o.id: o.label for o in options})}
    if heads:
        qs["win"] = Noul("The side to move wins this game.")
        qs["outcome"] = Score("Final outcome for the side to move.", OUTCOME_LEVELS)
    return qs


# ------------------------------------------------------------------ session

class BackgammonSession:
    """One game. Player 0/1 alternate; ``pos`` is always from ``to_move``'s view.

    Dice come only from ``dice_seed`` (default: ``seed``) or an explicit
    ``dice_sequence`` (first element = opening roll, doubles skipped), so two
    sessions with the same dice source see identical rolls whatever is played.
    """

    def __init__(self, seed: int, move_time_ms: float | None = 1000.0, max_turns: int = 400,
                 dice_seed: int | None = None,
                 dice_sequence: Sequence[tuple[int, int]] | None = None,
                 position: Sequence[int] | None = None):
        self.seed = seed
        self.move_time_ms = move_time_ms
        self.max_turns = max_turns
        self._rng = random.Random(seed if dice_seed is None else dice_seed)
        self._seq = list(dice_sequence or [])
        d1, d2 = self._roll()
        while d1 == d2:
            d1, d2 = self._roll()
        self.to_move = 0 if d1 > d2 else 1
        self.dice: tuple[int, int] = (max(d1, d2), min(d1, d2))
        if position is None:
            self.pos: Position = initial_position()
        else:
            self.pos = tuple(int(v) for v in position)      # plain ints: observation stays JSON-safe
            if len(self.pos) != 28 or checker_counts(self.pos) != (N_CHECKERS, N_CHECKERS):
                raise ValueError("position must have 28 entries and 15 checkers per side")
        self.turn = 0
        self.done = False
        self.score = 0.0
        self.result: dict[str, Any] | None = None
        self.history: list[tuple[int, tuple[int, int], str]] = []
        self._opts: list[Option] | None = None

    def _roll(self) -> tuple[int, int]:
        if self._seq:
            a, b = self._seq.pop(0)
            return int(a), int(b)
        return self._rng.randint(1, 6), self._rng.randint(1, 6)

    def legal_options(self) -> list[Option]:
        if self.done:
            return []
        if self._opts is None:
            self._opts = [Option(mid, mid, after)
                          for mid, after in legal_moves_cached(self.pos, *self.dice)]
        return self._opts

    def observation(self) -> dict:
        p = self.pos
        pm, po = pip_counts(p)
        return {
            "game": "backgammon", "to_move": self.to_move, "turn": self.turn,
            "dice": list(self.dice), "board": list(p[1:25]),
            "bar_mover": p[BAR], "bar_opp": p[OPP_BAR], "off_mover": p[OFF], "off_opp": p[OPP_OFF],
            "pip_mover": pm, "pip_opp": po,
            "options": [{"id": o.id, "label": o.label} for o in self.legal_options()],
            "move_time_ms": self.move_time_ms, "done": self.done,
            "ascii": render_ascii(p, self.dice, self.turn),
        }

    def step(self, option_id: str | None, latency_ms: float) -> StepInfo:
        if self.done:
            raise RuntimeError("game is over")
        opts = self.legal_options()
        by_id = {o.id: o for o in opts}
        reason = "ok"
        if self.move_time_ms is not None and latency_ms > self.move_time_ms:
            reason = "deadline_missed"
        elif option_id is None:
            reason = "no_answer"
        elif option_id not in by_id:
            reason = "invalid"
        opt = by_id[option_id] if reason == "ok" else opts[0]
        mover = self.to_move
        self.history.append((mover, self.dice, opt.id))
        info: dict[str, Any] = {"reason": reason, "move": opt.id, "dice": list(self.dice),
                                "player": mover, "turn": self.turn}
        self.turn += 1
        pts = win_points(opt.payload)
        reward = 0.0
        if pts:
            self.done = True
            reward = float(pts)
            self.score = float(pts if mover == 0 else -pts)
            self.result = {"winner": mover, "points": pts, "turns": self.turn, "reason": "finished"}
            self.pos = opt.payload
        else:
            self.pos = flip(opt.payload)
            self.to_move = 1 - mover
            self.dice = self._roll()
            if self.turn >= self.max_turns:
                self.done = True
                self.result = {"winner": None, "points": 0, "turns": self.turn, "reason": "turn_limit"}
        self._opts = None
        if self.done:
            info["result"] = dict(self.result)
        return StepInfo(applied=reason == "ok", reward=reward, info=info)


# ------------------------------------------------------------------ matches

def play_game(engines: Sequence[Any], seed: int, ask_heads: bool = True,
              call_on_forced: bool = False, **kw) -> dict:
    """Play one game; engines[i] plays player i. kw -> BackgammonSession.

    Forced turns (a single option) are auto-played unless ``call_on_forced``.
    Engines receive the plain JSON observation only (no session handle, so no
    access to the dice RNG); afterstates come from ``legal_moves_cached``.
    """
    s = BackgammonSession(seed, **kw)
    lat: dict[int, list[float]] = {0: [], 1: []}
    reasons: Counter = Counter()
    while not s.done:
        opts = s.legal_options()
        if len(opts) == 1 and not call_on_forced:
            s.step(opts[0].id, 0.0)
            reasons["forced"] += 1
            continue
        state = s.observation()
        eng = engines[s.to_move]
        with Timer() as t:
            res = eng.decide(state, make_questions(opts, ask_heads))
        ms = float(res.meta.get("sim_latency_ms", t.ms)) if res.meta else t.ms
        lat[s.to_move].append(ms)
        info = s.step(res.choice("action"), ms)
        reasons[info.info["reason"]] += 1
    r = s.result or {}
    return {"winner": r.get("winner"), "points": r.get("points", 0), "score": s.score,
            "turns": s.turn, "latencies": lat, "reasons": reasons, "end": r.get("reason")}


def play_match(engine0: Any, engine1: Any, seed: int, n_games: int, swap_colours: bool = True,
               **kw) -> dict:
    """n_games games; with swap_colours consecutive games share dice (seed) with colours swapped.

    Points are from engine0's view. Per-game seed = seed + pair index.
    """
    games = []
    for g in range(n_games):
        gseed = seed + (g // 2 if swap_colours else g)
        e0_colour = g % 2 if swap_colours else 0
        engs = (engine0, engine1) if e0_colour == 0 else (engine1, engine0)
        r = play_game(engs, gseed, **kw)
        pts0 = r["score"] if e0_colour == 0 else -r["score"]
        games.append({"seed": gseed, "engine0_colour": e0_colour, "winner": r["winner"],
                      "engine0_points": pts0, "turns": r["turns"],
                      "lat0": r["latencies"][e0_colour], "lat1": r["latencies"][1 - e0_colour],
                      "reasons": r["reasons"]})
    w0 = sum(1 for x in games if x["engine0_points"] > 0)
    w1 = sum(1 for x in games if x["engine0_points"] < 0)
    lat0 = [v for x in games for v in x["lat0"]]
    lat1 = [v for x in games for v in x["lat1"]]
    return {"engine0": getattr(engine0, "name", "engine0"), "engine1": getattr(engine1, "name", "engine1"),
            "n_games": n_games, "wins0": w0, "wins1": w1, "draws": n_games - w0 - w1,
            "win_rate0": w0 / max(1, n_games),
            "points0": sum(x["engine0_points"] for x in games),
            "ppg0": sum(x["engine0_points"] for x in games) / max(1, n_games),
            "mean_ms0": sum(lat0) / max(1, len(lat0)), "mean_ms1": sum(lat1) / max(1, len(lat1)),
            "games": games}
