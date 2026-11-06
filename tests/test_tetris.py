"""Tetris rules: rotation tables, bag, placements, line clears, real-time semantics."""
import json
from dataclasses import dataclass

import numpy as np
import pytest

from jev_arena.games.tetris import (CANDIDATES, GRAVITY_MS, H, LINE_POINTS, PIECES, ROTATIONS,
                                    TetrisSession, enumerate_placements, gravity_ms,
                                    options_from_state, play_episode, rows_from_strings)
from jev_arena.games.tetris_features import (EL_TETRIS_WEIGHTS, N_FEATURES, board_features,
                                             feature_names, features_for_options, state_features)
from jev_arena.jev import DecisionResult, choice_answer

EMPTY = [0] * H


def test_rotation_tables():
    srs_t = {(1, 0), (0, 1), (1, 1), (2, 1)}
    assert set(ROTATIONS["T"][0]) == srs_t
    assert set(ROTATIONS["T"][1]) == {(1, 0), (1, 1), (2, 1), (1, 2)}
    assert set(ROTATIONS["I"][1]) == {(2, 0), (2, 1), (2, 2), (2, 3)}
    assert set(ROTATIONS["I"][3]) == {(1, 0), (1, 1), (1, 2), (1, 3)}
    for p in PIECES:
        states = ROTATIONS[p]
        assert len(states) == 4 and all(len(s) == 4 for s in states)
        assert len(set(states)) == (1 if p == "O" else 4)


def test_empty_board_option_counts():
    expected = dict(O=9, I=17, T=34, S=17, Z=17, J=34, L=34)
    for p, n in expected.items():
        pls = enumerate_placements(EMPTY, p)
        assert len(pls) == n == len(CANDIDATES[p])
        assert len({pl.id for pl in pls}) == n
        assert len({pl.rows for pl in pls}) == n          # distinct afterstates


def test_general_path_matches_fast_path():
    # A column-0 tower reaching row 18 forces the general (BFS) path; placements
    # not touching column 0 must equal the fast path on a board where the tower
    # is one row lower.
    general = rows_from_strings(["#........."] * 19)
    fast = rows_from_strings(["#........."] * 18)
    assert general[18] and not fast[18]
    for p in PIECES:
        g = {(pl.id, pl.by) for pl in enumerate_placements(general, p) if pl.col >= 1}
        f = {(pl.id, pl.by) for pl in enumerate_placements(fast, p) if pl.col >= 1}
        assert g == f and g


def test_seven_bag_and_determinism():
    s = TetrisSession(7, realtime=False)
    for _ in range(69):
        s._spawn()
    seq = s.history
    assert len(seq) == 70
    for i in range(0, 70, 7):
        assert sorted(seq[i:i + 7]) == sorted(PIECES)
    a = play_episode(_First(), 3, realtime=False, max_pieces=40)
    b = play_episode(_First(), 3, realtime=False, max_pieces=40)
    assert a["lines"] == b["lines"] and a["pieces"] == b["pieces"]


def test_sequences_differ_by_seed():
    def seq(seed):
        s = TetrisSession(seed, realtime=False, max_pieces=30)
        while not s.done:
            s.step(s.legal_options()[-1].id, 0)
        return s.history
    assert seq(1) == seq(1) and seq(1) != seq(2)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_line_clears(n):
    # n full-but-one rows with a gap at column 9; vertical I fills it.
    board = ["#########."] * n
    s = TetrisSession(0, realtime=False)
    s.load_board(rows_from_strings(board), current="I")
    opt = next(o for o in s.legal_options() if o.id == "r1x9")
    assert opt.payload.lines == n
    info = s.step("r1x9", 0)
    assert info.reward == n and s.lines == n and s.score == n
    assert info.info["points"] == LINE_POINTS[n]
    assert s.rows == rows_from_strings([".........#"] * (4 - n))


def test_observation_schema():
    s = TetrisSession(5, level=8)
    obs = s.observation()
    json.dumps(obs)
    for k in ("game", "board", "heights", "current", "preview", "level", "gravity_ms", "lines",
              "pieces", "options", "time_to_lock_ms"):
        assert k in obs
    assert obs["game"] == "tetris" and len(obs["board"]) == 20 and all(len(r) == 10 for r in obs["board"])
    assert obs["gravity_ms"] == pytest.approx(8 * 1000 / 60)
    assert obs["time_to_lock_ms"] == pytest.approx(s.drop_rows * obs["gravity_ms"] + 500)
    assert {"id", "label"} <= set(obs["options"][0])
    assert "rotation" in obs["options"][0]["label"]
    assert [o.id for o in options_from_state(obs)] == [o["id"] for o in obs["options"]]


def test_gravity_table():
    assert len(GRAVITY_MS) == 30
    assert gravity_ms(0) == pytest.approx(800) and gravity_ms(5) == pytest.approx(383.33, abs=0.01)
    assert gravity_ms(9) == pytest.approx(100) and gravity_ms(19) == pytest.approx(33.33, abs=0.01)
    assert gravity_ms(40) == pytest.approx(1000 / 60)


def test_progressive_level():
    s = TetrisSession(0, level=3, progressive=True, realtime=False)
    s.lines = 25
    assert s.level == 5


def test_topout_on_spawn_collision():
    s = TetrisSession(0, realtime=False)
    s.load_board(rows_from_strings(["####.#####"] * 21 + ["...#######"]))
    assert s.done and s.topped_out and s.legal_options() == []


# ------------------------------------------------------------ real time

def _rt_session(**kw):
    s = TetrisSession(0, level=19, **kw)
    s.load_board(EMPTY, current="T")
    return s


def test_realtime_slow_answer_locks_where_it_fell():
    s = _rt_session()
    deadline = s.time_to_lock_ms
    info = s.step("r0x7", deadline + 100)
    assert not info.applied and info.info["reason"] == "locked_before_answer"
    assert info.info["rows_fallen"] == 20
    assert info.info["executed"] == "r0x3"                      # spawn column
    assert info.info["piece_time_ms"] == pytest.approx(deadline)


def test_realtime_fast_answer_executes_exactly():
    s = _rt_session()
    target = next(o for o in s.legal_options() if o.id == "r1x8")
    info = s.step("r1x8", 5.0)
    assert info.applied and info.info["reason"] == "executed"
    assert info.info["executed"] == "r1x8" and tuple(s.rows) == target.payload.rows
    assert info.info["inputs"] == 1 + 4                        # rotate + 4 shifts
    assert info.info["piece_time_ms"] == pytest.approx(5.0 + 5 * 16.7)


def test_realtime_missed_answer_drops_in_place():
    s = _rt_session()
    info = s.step(None, 50.0)
    assert not info.applied and info.info["reason"] == "deadline_missed"
    assert info.info["executed"] == "r0x3"
    info = s.step("nonsense", 1.0)
    assert info.info["reason"] == "invalid_option"


def test_realtime_path_blocked():
    # tower in column 6 up to height 12; target is far right (col 7).
    board = ["......#..."] * 12
    s = TetrisSession(0, level=19)
    s.load_board(rows_from_strings(board), current="O")
    assert any(o.id == "r0x8" for o in s.legal_options())    # reachable at spawn
    lat = 15 * gravity_ms(19) + 1                             # fell 15 rows -> row 6
    info = s.step("r0x8", lat)
    assert info.info["rows_fallen"] == 15
    assert not info.applied and info.info["reason"] == "path_blocked"
    assert info.info["executed"] == "r0x4"                    # stopped next to the tower
    # same answer, fast -> executed
    s2 = TetrisSession(0, level=19)
    s2.load_board(rows_from_strings(board), current="O")
    assert s2.step("r0x8", 1.0).applied


def test_turn_based_ignores_latency():
    s = TetrisSession(0, level=29, realtime=False)
    s.load_board(EMPTY, current="T")
    info = s.step("r1x8", 1e6)
    assert info.applied and info.info["rows_fallen"] == 0


def test_episode_ends_at_max_pieces():
    r = play_episode(_First(), 0, realtime=False, max_pieces=10)
    assert r["pieces"] <= 10 and len(r["latencies"]) == r["pieces"]


# ------------------------------------------------------------ features

def _ref_features(rows):
    """Slow reference implementation on a 2-D grid (top-down)."""
    g = np.array([[(rows[y] >> c) & 1 for c in range(10)] for y in range(H - 1, -1, -1)], bool)
    rt = sum(int(a != b) for r in g for a, b in zip([True, *r], [*r, True]))
    ct = 0
    for c in range(10):
        col = list(g[::-1, c])                      # bottom-up
        ct += sum(int(a != b) for a, b in zip([True] + col[:-1], col))
    holes = depth = 0
    hole_rows = set()
    for c in range(10):
        seen = 0
        for y in range(H):
            if g[y, c]:
                seen += 1
            elif seen:
                holes += 1
                depth += seen
                hole_rows.add(y)
    wells = 0
    for c in range(10):
        run = 0
        for y in range(H):
            l = c == 0 or g[y, c - 1]
            r = c == 9 or g[y, c + 1]
            if not g[y, c] and l and r:
                run += 1
                wells += run
            else:
                run = 0
    heights = [next((H - y for y in range(H) if g[y, c]), 0) for c in range(10)]
    return rt, ct, holes, wells, heights, depth, len(hole_rows)


BOARDS = [
    ["..........", "#.#.......", "###...####"],
    ["#.........", "#...##....", "#.#.##.#.#", "##########", "#.######.#"],
    ["....#.....", "....#.....", "#...#....#", "##.###.###"],
    [],
]


@pytest.mark.parametrize("board", BOARDS)
def test_features_match_reference(board):
    rows = rows_from_strings(board)
    f = state_features(rows)
    rt, ct, holes, wells, heights, depth, hole_rows = _ref_features(rows)
    names = {n: f[i] for i, n in enumerate(feature_names)}
    assert names["row_transitions"] == rt and names["col_transitions"] == ct
    assert names["holes"] == holes == names["holes_b"] and names["cum_wells"] == wells
    assert [names[f"h{c}"] for c in range(10)] == heights
    assert names["hole_depth"] == depth and names["rows_with_holes"] == hole_rows
    assert names["max_height"] == max(heights)
    assert names["bumpiness"] == sum(abs(a - b) for a, b in zip(heights, heights[1:]))


def test_features_hand_values():
    rows = rows_from_strings(["#.#.......", "###...####"])
    f = dict(zip(feature_names, state_features(rows)))
    assert f["holes"] == 0
    # wells: col1 depth 1 (row 2; cols 0,2 filled) ; col 9 has wall right? row2 col9 empty, col8 empty -> no
    assert f["cum_wells"] == 1
    rows = rows_from_strings(["####......", "#..#......"])
    f = dict(zip(feature_names, state_features(rows)))
    assert f["holes"] == 2 and f["rows_with_holes"] == 1 and f["hole_depth"] == 2
    # deep well at column 0 of depth 3 -> 1+2+3
    rows = rows_from_strings([".#", ".#", ".#"])
    assert dict(zip(feature_names, state_features(rows)))["cum_wells"] == 6


def test_features_for_options_and_eroded():
    s = TetrisSession(0, realtime=False)
    s.load_board(rows_from_strings(["#########."] * 2), current="I")
    F = features_for_options(s)
    assert F.shape == (len(s.legal_options()), N_FEATURES) == (17, len(feature_names))
    i = [o.id for o in s.legal_options()].index("r1x9")
    assert F[i, feature_names.index("lines")] == 2
    assert F[i, 1] == 2 * 2                                   # 2 lines x 2 piece cells
    assert F[i, 0] == pytest.approx(2.5)                      # rows 0..3 -> centre 1.5 (+1)
    obs = s.observation()
    assert np.array_equal(features_for_options(obs), F)
    assert len(EL_TETRIS_WEIGHTS) == 6


def test_board_features_batch_shape():
    rows = np.zeros((5, H), np.int64)
    assert board_features(rows).shape == (5, N_FEATURES)


@dataclass
class _First:
    name: str = "first"

    def decide(self, state, questions):
        ids = list(questions["action"].options)
        return DecisionResult({"action": choice_answer(ids, [1.0] + [0.0] * (len(ids) - 1))},
                              self.name, 0.0, {"sim_latency_ms": 0.0})


# ------------------------------------------------------------ regression / references

import math
import random

from jev_arena.games.tetris import GRAVITY_FRAMES, SPAWN_X, SPAWN_Y, VISIBLE, W, board_strings


def _cells(p, r, bx, by):
    return [(bx + x, by - y) for x, y in ROTATIONS[p][r]]


def _free(grid, cells):
    return all(0 <= x < W and 0 <= y < H and not grid[y][x] for x, y in cells)


def _ref_rotate(grid, p, r, bx, by, d):
    nr = (r + d) % 4
    for k in (0, -1, 1):
        if _free(grid, _cells(p, nr, bx + k, by)):
            return nr, bx + k
    return None


def _ref_lock(grid, cells):
    g = [row[:] for row in grid]
    for x, y in cells:
        g[y][x] = True
    keep = [row for row in g if not all(row)]
    lines = H - len(keep)
    g = keep + [[False] * W for _ in range(lines)]
    rows = tuple(sum(1 << c for c in range(W) if row[c]) for row in g)
    return rows, lines, min(y for _, y in cells) >= VISIBLE


def _grid(rows):
    return [[bool(rows[y] >> c & 1) for c in range(W)] for y in range(H)]


def _ref_placements(rows, p):
    """Grid reference: rotate at spawn (kicks 0,-1,1), shift, drop, dedup cells then board."""
    grid = _grid(rows)
    if not _free(grid, _cells(p, 0, SPAWN_X, SPAWN_Y)):
        return []
    out, seen_cells, seen_rows = [], set(), set()
    for r, seq in enumerate(((), (1,), (1, 1), (-1,))):
        st = (0, SPAWN_X)
        for d in seq:
            st = st and _ref_rotate(grid, p, st[0], st[1], SPAWN_Y, d)
        if not st:
            continue
        xs = [st[1]]
        for step in (-1, 1):
            bx = st[1]
            while _free(grid, _cells(p, r, bx + step, SPAWN_Y)):
                bx += step
                xs.append(bx)
        for bx in sorted(xs):
            by = SPAWN_Y
            while _free(grid, _cells(p, r, bx, by - 1)):
                by -= 1
            cells = _cells(p, r, bx, by)
            key = frozenset(cells)
            if key in seen_cells:
                continue
            seen_cells.add(key)
            res = _ref_lock(grid, cells)
            if res[0] in seen_rows:
                continue
            seen_rows.add(res[0])
            out.append((f"r{r}x{min(x for x, _ in cells)}", *res))
    return out


def _random_board(rng, max_h=22):
    rows = [0] * H
    h = rng.randint(0, max_h)
    dens = rng.random()
    for y in range(h):
        m = sum(1 << c for c in range(W) if rng.random() < dens)
        rows[y] = m if m != (1 << W) - 1 else m & ~(1 << rng.randrange(W))
    return rows


def test_placements_match_grid_reference():
    rng = random.Random(1)
    for i in range(600):
        rows = _random_board(rng, 22 if i % 2 else 8)
        for p in PIECES:
            got = [(pl.id, pl.rows, pl.lines, pl.topout) for pl in enumerate_placements(rows, p)]
            assert sorted(got) == sorted(_ref_placements(rows, p)), (board_strings(rows, H), p)
            assert len({g[1] for g in got}) == len(got)


def test_options_unique_by_board_after_clear():
    rows = rows_from_strings(["......#...", "#.#.#.#...", "#.#.###...", "#######...",
                              "#######...", "#######.#."])
    pls = enumerate_placements(rows, "T")
    assert len({pl.rows for pl in pls}) == len(pls)
    ids = {pl.id for pl in pls}
    assert "r0x7" in ids and "r2x7" not in ids                 # same board -> first id kept


def test_lock_out_ends_game():
    s = TetrisSession(0, realtime=False)
    s.load_board(rows_from_strings(["##.#######"] * 20), current="T")
    opts = s.legal_options()
    assert opts and all(o.payload.topout for o in opts)
    info = s.step(opts[0].id, 0)
    assert info.info["topped_out"] and s.done and s.topped_out


def test_line_clear_in_hidden_rows_shifts_down():
    rows = rows_from_strings(["#########."] * 4)
    rows[20], rows[21] = 0b11, 0b1                  # hidden cells (general path)
    s = TetrisSession(0, realtime=False)
    s.load_board(rows, current="I")
    pl = next(p for p in s.legal_options() if p.id == "r1x9").payload
    assert pl.lines == 4 and not pl.topout          # vertical I fills col 9 of rows 0..3
    assert pl.rows[16:18] == (0b11, 0b1) and pl.rows[18:] == (0,) * 4 and not any(pl.rows[:16])
    s.step("r1x9", 0)
    assert s.rows[16:18] == [0b11, 0b1]


def test_points_scale_with_level_and_progressive_level_up():
    s = TetrisSession(0, level=4, realtime=False)
    s.load_board(rows_from_strings(["#########."] * 4), current="I")
    assert s.step("r1x9", 0).info["points"] == 1200 * 5
    s = TetrisSession(0, level=3, progressive=True, realtime=False)
    levels = []
    for _ in range(4):
        s.load_board(rows_from_strings(["#########."] * 4), current="I")
        levels.append(s.step("r1x9", 0).info["level"])
    assert levels == [3, 3, 3, 4] and s.lines == 16 and s.level == 4
    assert s.points == 1200 * 4 * 3 + 1200 * 5


def test_non_finite_latency_is_never_answered():
    for L in (math.inf, math.nan):
        s = _rt_session()
        info = s.step("r1x8", L)
        assert not info.applied and info.info["reason"] == "locked_before_answer"
        assert info.info["piece_time_ms"] == pytest.approx(s.sim_time_ms)
        assert math.isfinite(s.sim_time_ms)


@pytest.mark.parametrize("level,L", [(19, 100.0), (8, 400.0), (29, 50.0), (0, 1600.0)])
def test_rows_fallen_at_exact_multiples_of_g(level, L):
    s = TetrisSession(0, level=level)
    s.load_board(EMPTY, current="T")
    frames = round(L * 60 / 1000)
    assert s.step(None, L).info["rows_fallen"] == frames // GRAVITY_FRAMES[level]


def test_executed_none_when_locked_under_overhang():
    s = TetrisSession(0, level=19)
    s.load_board(rows_from_strings(["......####", "####....##", "####....##"]), current="O")
    r0x6 = next(o for o in s.legal_options() if o.id == "r0x6")
    info = s.step("r0x8", s.drop_rows * s.gravity_ms + 10)
    assert info.info["reason"] == "path_blocked" and not info.applied
    assert info.info["executed"] is None
    assert info.info["rows_after"] == tuple(s.rows) != r0x6.payload.rows


def test_stale_session_state_rebuilds_options():
    s = TetrisSession(0, realtime=False)
    old = dict(s.observation(), _session=s)
    want = [o.id for o in options_from_state(dict(old, _session=None))]
    s.step(s.legal_options()[0].id, 0)
    got = options_from_state(old)
    assert [o.id for o in got] == want and got[0].label.startswith(old["current"])


def test_lock_delay_starts_on_landing_during_inputs():
    # O at level 0 (g=800): lands at 16000 ms; both answers arrive near the landing.
    for L, inputs in ((15990.0, 2), (16000.5, 1)):
        s = TetrisSession(0, level=0, lock_delay_ms=30.0)
        s.load_board(EMPTY, current="O")
        info = s.step("r0x8", L).info
        assert info["reason"] == "locked_during_input" and info["inputs"] == inputs
        assert info["piece_time_ms"] == pytest.approx(16030.0)


def test_shift_onto_ledge_starts_lock_delay_and_leaving_resets_it():
    # Ledge in cols 6..7 rows 0..9. The O (cols 4..5) answers at bottom row 10;
    # the first shift (cols 5..6) sets it on the ledge at 8017.7 ms.
    board = ["......##.."] * 10
    L = 10 * 800.0 + 1.0
    s = TetrisSession(0, level=0, lock_delay_ms=20.0)
    s.load_board(rows_from_strings(board), current="O")
    info = s.step("r0x8", L).info
    assert info["rows_fallen"] == 10 and info["reason"] == "locked_during_input"
    assert info["inputs"] == 2 and info["piece_time_ms"] == pytest.approx(L + 16.7 + 20.0)
    # long lock delay: it slides off the ledge (cols 8..9) and drops to the floor
    s = TetrisSession(0, level=0, lock_delay_ms=500.0)
    s.load_board(rows_from_strings(board), current="O")
    info = s.step("r0x8", L).info
    assert info["reason"] == "executed" and info["inputs"] == 4 and s.rows[0] == 0b1111000000


def _ref_realtime(rows, p, goal, g, L, input_ms, lock):
    """Event-driven reference -> (reason, final (r, bx, by), time, inputs)."""
    grid = _grid(rows)
    L = L if math.isfinite(L) else math.inf
    by = SPAWN_Y
    while _free(grid, _cells(p, 0, SPAWN_X, by - 1)):
        by -= 1
    rest_y = by
    grounded = lambda r, bx, y: not _free(grid, _cells(p, r, bx, y - 1))
    # straight fall before the answer
    t_land = (SPAWN_Y - rest_y) * g
    if L > t_land + lock:
        return "locked_before_answer", (0, SPAWN_X, rest_y), t_land + lock, 0
    seq = list(((), (1,), (1, 1), (-1,))[goal.rot])
    k = int(L / g + 1e-9) + 1 if L < t_land else SPAWN_Y - rest_y + 1   # next tick index
    r, bx, y = 0, SPAWN_X, SPAWN_Y - (k - 1)
    rest = t_land if y == rest_y else None
    t, n, reason = L, 0, "executed"
    while True:
        if seq:
            d = seq[0]
        elif bx != goal.bx:
            d = 1 if goal.bx > bx else -1
        else:
            break
        t_in = t + input_ms
        while True:
            nxt = min(k * g, t_in)
            if rest is not None and rest + lock + 1e-6 < nxt:
                return "locked_during_input", (r, bx, y), rest + lock, n
            if k * g > t_in + 1e-6:
                break
            if rest is None:
                y -= 1
                if grounded(r, bx, y):
                    rest = k * g
            k += 1
        t = t_in
        if seq:
            seq.pop(0)
            st = _ref_rotate(grid, p, r, bx, y, d)
        else:
            st = (r, bx + d) if _free(grid, _cells(p, r, bx + d, y)) else None
        if st is None:
            reason = "path_blocked"
            break
        r, bx = st
        n += 1
        rest = (rest if rest is not None else t_in) if grounded(r, bx, y) else None
    while not grounded(r, bx, y):
        y -= 1
    return reason, (r, bx, y), t, n


def test_realtime_matches_event_reference():
    rng = random.Random(7)
    checked = 0
    for i in range(1500):
        rows = _random_board(rng, 14)
        p = rng.choice(PIECES)
        level = rng.choice((0, 5, 8, 13, 19, 29))
        lock = rng.choice((500.0, 100.0, 30.0, 5.0))
        s = TetrisSession(i, level=level, lock_delay_ms=lock)
        s.load_board(rows, current=p)
        opts = s.legal_options()
        if not opts:
            continue
        goal = rng.choice(opts).payload
        t_land = s.drop_rows * s.gravity_ms
        L = rng.choice((rng.uniform(0, t_land + lock + 50), t_land + rng.uniform(-60, 60),
                        rng.uniform(0, 60)))
        L = max(L, 0.0)
        reason, (r, bx, by), t, n = _ref_realtime(s.rows, p, goal, s.gravity_ms, L, s.input_ms, lock)
        before = list(s.rows)
        info = s.step(goal.id, L).info
        exp_rows = _ref_lock(_grid(before), _cells(p, r, bx, by))[0]
        assert info["rows_after"] == exp_rows, (i, reason, info["reason"])
        assert info["piece_time_ms"] == pytest.approx(t) and info["inputs"] == n
        got = info["reason"]
        if reason == "path_blocked" and exp_rows == goal.rows:
            reason = "executed"
        if reason == "executed" and exp_rows != goal.rows:
            reason = "path_diverted"
        assert got == reason, i
        checked += 1
    assert checked > 1000


def test_realtime_replay_from_recorded_latencies():
    @dataclass
    class _Jittery:
        name: str = "jittery"

        def __post_init__(self):
            self.rng = random.Random(5)

        def decide(self, state, questions):
            ids = list(questions["action"].options)
            lat = self.rng.choice((0.0, 40.0, 150.0, 900.0, math.inf))
            return DecisionResult({"action": choice_answer(ids, [1.0] + [0.0] * (len(ids) - 1))},
                                  self.name, 0.0, {"sim_latency_ms": lat})
    a = play_episode(_Jittery(), 4, questions=("action",), level=8, max_pieces=60)
    b = play_episode(_Jittery(), 4, questions=("action",), level=8, max_pieces=60)
    assert a["latencies"] == b["latencies"] and a["sim_time_ms"] == b["sim_time_ms"]
    assert a["lines"] == b["lines"] and a["reasons"] == b["reasons"]
    assert a["reasons"]["locked_before_answer"] > 0 and math.isfinite(a["sim_time_ms"])
