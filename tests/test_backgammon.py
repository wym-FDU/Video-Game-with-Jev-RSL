"""Rules, session and encoding tests for backgammon."""
from __future__ import annotations

import json
import random
import time

import numpy as np
import pytest

from jev_arena.games import backgammon as bg
from jev_arena.games.backgammon import (BackgammonSession, afterstates, checker_counts, flip,
                                        initial_position, legal_moves, pip_counts, win_points)
from jev_arena.games.bg_encoding import encode, encode_batch


def make(mover: dict[int, int], opp: dict[int, int], bar=0, obar=0) -> tuple:
    """Position from {point: count} dicts (mover coordinates); off counts fill to 15."""
    p = [0] * 28
    for k, v in mover.items():
        p[k] = v
    for k, v in opp.items():
        assert p[k] == 0
        p[k] = -v
    p[0], p[25] = bar, obar
    p[26] = 15 - bar - sum(mover.values())
    p[27] = 15 - obar - sum(opp.values())
    return tuple(p)


def ids(pos, d1, d2):
    return [m for m, _ in legal_moves(pos, d1, d2)]


# ------------------------------------------------- independent reference generator

def ref_step(p, d):
    """Naive single moves (independent of bg._single)."""
    p = list(p)
    res = []
    if p[0] > 0:
        srcs = [25]
    else:
        srcs = [i for i in range(1, 25) if p[i] > 0]
    all_home = p[0] == 0 and all(p[i] <= 0 for i in range(7, 25))
    for s in srcs:
        t = s - d
        q = list(p)
        if s == 25:
            q[0] -= 1
        else:
            q[s] -= 1
        if t >= 1:
            if q[t] <= -2:
                continue
            if q[t] == -1:
                q[t] = 0
                q[25] += 1
            q[t] += 1
        else:
            if not all_home:
                continue
            if t < 0 and any(p[i] > 0 for i in range(s + 1, 7)):
                continue
            q[26] += 1
        res.append(tuple(q))
    return res


def ref_afterstates(p, d1, d2):
    orders = [(d1,) * 4] if d1 == d2 else [(d1, d2), (d2, d1)]
    found = {}  # afterstate -> set of (n dice, dice used first)
    for order in orders:
        frontier = [(p, ())]
        for d in order:
            nxt = []
            for q, used in frontier:
                for r in ref_step(q, d):
                    nxt.append((r, used + (d,)))
            for r, used in nxt:
                found.setdefault(r, set()).add(used)
            frontier = nxt
    if not found:
        return {p}
    mx = max(len(u) for us in found.values() for u in us)
    best = {r: us for r, us in found.items() if any(len(u) == mx for u in us)}
    if mx == 1 and d1 != d2:
        hi = max(d1, d2)
        if any(u == (hi,) for us in best.values() for u in us):
            best = {r: us for r, us in best.items() if (hi,) in us}
    return set(best)


def random_positions(n_games=30, seed=0):
    rng = random.Random(seed)
    out = []
    for g in range(n_games):
        s = BackgammonSession(seed * 1000 + g, move_time_ms=None)
        while not s.done:
            out.append(s.pos)
            o = s.legal_options()
            s.step(rng.choice(o).id, 0.0)
    return out


# ----------------------------------------------------------------------- tests

def test_initial_position():
    p = initial_position()
    assert pip_counts(p) == (167, 167)
    assert checker_counts(p) == (15, 15)
    assert flip(p) == p


def test_flip_involution_and_pips():
    for p in random_positions(5, seed=3)[::7]:
        assert flip(flip(p)) == p
        pm, po = pip_counts(p)
        assert pip_counts(flip(p)) == (po, pm)
        assert checker_counts(flip(p)) == checker_counts(p)[::-1]


def test_opening_known_counts():
    p = initial_position()
    six_five = ids(p, 6, 5)
    assert len(six_five) == 7 and "24/13" in six_five and "13/2" in six_five
    assert "8/5 6/5" in ids(p, 3, 1)
    assert "13/7 8/7" in ids(p, 6, 1)
    assert ids(p, 6, 6)[0] == "24/18(2) 13/7(2)"


def test_matches_reference_generator():
    rng = random.Random(7)
    positions = random_positions(25, seed=1)
    rolls = [(a, b) for a in range(1, 7) for b in range(a, 7)]
    for p in rng.sample(positions, 250):
        for d1, d2 in rng.sample(rolls, 4):
            got = afterstates(p, d1, d2)
            assert len(got) == len(set(got))
            assert set(got) == ref_afterstates(p, d1, d2), (p, d1, d2)


def test_ids_unique_sorted_and_deterministic():
    for p in random_positions(5, seed=4)[::5]:
        for d in [(6, 5), (3, 3), (2, 1)]:
            mv = legal_moves(p, *d)
            assert len({m for m, _ in mv}) == len(mv)
            assert len({a for _, a in mv}) == len(mv)
            assert mv == legal_moves(p, *d)


def test_max_dice_rule():
    # lone checker on 13 (rest off); 12 blocked: the 1 is only playable after the 6
    p = make({13: 1}, {12: 2, 20: 13})
    assert ids(p, 6, 1) == ["13/6"]


def test_higher_die_rule():
    # 13/7 and 13/8 both legal but no continuation (2 blocked): must play the 6
    p = make({13: 1}, {2: 2, 20: 13})
    assert ids(p, 6, 5) == ["13/7"]
    # only the lower die playable -> play it
    q = make({13: 1}, {7: 2, 2: 2, 20: 11})
    assert ids(q, 6, 5) == ["13/8"]


def test_bar_entry_mandatory_and_blocked():
    p = make({13: 14}, {20: 3, 10: 12}, bar=1)
    for m in ids(p, 6, 1):
        assert m.startswith("bar/")
    two = make({13: 13}, {10: 15}, bar=2)
    assert ids(two, 6, 1) == ["bar/24 bar/19"]
    closed = make({13: 14}, {19: 2, 20: 2, 21: 2, 22: 2, 23: 2, 24: 2, 10: 3}, bar=1)
    assert ids(closed, 6, 1) == ["pass"]
    assert afterstates(closed, 6, 1) == [closed]
    # 6 blocked, 1 open: enter with the 1, then the 6 may be played elsewhere
    half = make({13: 14}, {19: 2, 10: 13}, bar=1)
    assert all(m.startswith("bar/") for m in ids(half, 6, 1))
    assert "bar/24 13/7" in ids(half, 6, 1)


def test_bear_off_rules():
    p = make({5: 1, 3: 1}, {20: 15})
    got = ids(p, 6, 1)
    assert set(got) == {"5/off 3/2", "5/off"}       # "5/off" = 5/4 4/off (3 stays)
    assert set(ids(p, 6, 4)) == {"5/off 3/off", "5/1 3/off"}
    # cannot bear off with a checker outside, but can after bringing it in
    q = make({7: 1, 3: 1}, {20: 15})
    assert "7/off" in ids(q, 6, 1)
    assert not any("3/off" in m for m in ids(q, 6, 1))
    # higher die from the highest point only
    r = make({4: 1, 2: 2}, {20: 15})
    assert set(ids(r, 6, 5)) == {"4/off 2/off"}
    assert ids(make({6: 2}, {20: 15}), 6, 6) == ["6/off(2)"]


def test_hitting_sends_to_bar():
    p = make({13: 15}, {10: 1, 20: 14})
    mv = dict(legal_moves(p, 3, 1))
    a = mv["13/12 13/10*"]
    assert a[25] == 1 and a[10] == 1
    assert checker_counts(a) == (15, 15)


@pytest.mark.parametrize("opp,expected", [
    ({20: 14}, 1),            # opponent has borne off one
    ({20: 15}, 2),            # gammon
    ({20: 14, 3: 1}, 3),      # backgammon: opponent checker in winner's home
])
def test_scoring(opp, expected):
    pos = make({1: 1}, opp)
    s = BackgammonSession(0, position=pos, dice_sequence=[(2, 1)])
    assert s.to_move == 0
    info = s.step("1/off", 0.0)
    assert s.done and s.result["winner"] == 0 and s.result["points"] == expected
    assert s.score == expected and info.reward == expected
    assert win_points(s.pos) == expected


def test_backgammon_bar():
    a = make({}, {20: 14}, obar=1)
    assert win_points(a) == 3


def test_dice_determinism_and_dice_seed():
    def rolls(seed, policy_seed, **kw):
        rng = random.Random(policy_seed)
        s = BackgammonSession(seed, move_time_ms=None, **kw)
        out = []
        while not s.done:
            out.append(s.dice)
            s.step(rng.choice(s.legal_options()).id, 0.0)
        return out

    a, b = rolls(5, 1), rolls(5, 2)
    n = min(len(a), len(b))
    assert a[:n] == b[:n]
    assert rolls(99, 1, dice_seed=5)[:n] == a[:n]
    assert rolls(6, 1)[:20] != a[:20]
    s = BackgammonSession(0, dice_sequence=[(3, 3), (1, 4), (6, 6)])
    assert s.to_move == 1 and s.dice == (4, 1)


def test_opening_roll_no_doubles():
    for seed in range(50):
        s = BackgammonSession(seed)
        assert s.dice[0] > s.dice[1]


def test_deadline_and_invalid_fallback():
    s = BackgammonSession(1, move_time_ms=100.0)
    first = s.legal_options()[0].id
    last = s.legal_options()[-1].id
    info = s.step(last, 150.0)
    assert info.info["reason"] == "deadline_missed" and info.info["move"] == first and not info.applied
    s2 = BackgammonSession(1, move_time_ms=100.0)
    info = s2.step("nonsense", 1.0)
    assert info.info["reason"] == "invalid" and info.info["move"] == first
    s3 = BackgammonSession(1, move_time_ms=None)
    info = s3.step(last, 1e9)
    assert info.applied and info.info["move"] == last
    assert s3.to_move == 1 - info.info["player"]


def test_observation_schema():
    s = BackgammonSession(3)
    o = s.observation()
    json.dumps(o)
    for k in ("game", "to_move", "dice", "board", "bar_mover", "bar_opp", "off_mover",
              "off_opp", "pip_mover", "pip_opp", "options", "move_time_ms", "turn", "ascii"):
        assert k in o
    assert o["game"] == "backgammon" and len(o["board"]) == 24
    assert o["pip_mover"] == 167 and o["board"][5] == 5 and o["board"][0] == -2
    assert o["options"][0] == {"id": s.legal_options()[0].id, "label": s.legal_options()[0].label}
    assert bg.position_from_observation(o) == s.pos
    assert "X5" in o["ascii"] and "dice" in o["ascii"]


def test_random_selfplay_conservation():
    rng = random.Random(0)
    lens = []
    for g in range(200):
        s = BackgammonSession(g, move_time_ms=None)
        players = []
        while not s.done:
            assert checker_counts(s.pos) == (15, 15)
            assert all(v >= 0 for v in (s.pos[0], s.pos[25], s.pos[26], s.pos[27]))
            opts = s.legal_options()
            assert opts
            for o in opts:
                assert checker_counts(o.payload) == (15, 15)
            players.append(s.to_move)
            s.step(rng.choice(opts).id, 0.0)
        assert all(a != b for a, b in zip(players, players[1:]))
        assert s.result["reason"] == "finished"
        assert s.result["points"] in (1, 2, 3)
        assert s.score == (s.result["points"] if s.result["winner"] == 0 else -s.result["points"])
        lens.append(s.turn)
    assert 20 < np.mean(lens) < 400


def test_turn_limit_draw():
    s = BackgammonSession(0, max_turns=6)
    while not s.done:
        s.step(s.legal_options()[0].id, 0.0)
    assert s.result == {"winner": None, "points": 0, "turns": 6, "reason": "turn_limit"}
    assert s.score == 0


def test_movegen_speed():
    positions = random_positions(20, seed=9)
    rng = random.Random(1)
    t_nd, n_nd, t_d, n_d = 0.0, 0, 0.0, 0
    for p in positions:
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        t0 = time.perf_counter()
        legal_moves(p, d1, d2)
        dt = time.perf_counter() - t0
        if d1 == d2:
            t_d, n_d = t_d + dt, n_d + 1
        else:
            t_nd, n_nd = t_nd + dt, n_nd + 1
    ms_nd, ms_d = 1e3 * t_nd / n_nd, 1e3 * t_d / max(1, n_d)
    print(f"legal_moves: non-doubles {ms_nd:.3f} ms, doubles {ms_d:.3f} ms")
    assert n_d > 0 and ms_nd < 1.0 and ms_d < 5.0


def test_encoding():
    p = initial_position()
    e = encode(p)
    assert e.shape == (198,) and e.dtype == np.float32
    # mover: 2 on point 24 -> units [1,1,0,0]; 5 on point 6 -> [1,1,1,1]
    assert list(e[23 * 4:24 * 4]) == [1, 1, 0, 0]
    assert list(e[5 * 4:6 * 4]) == [1, 1, 1, 1.0]
    assert list(e[96 + 5 * 4:96 + 6 * 4]) == [1, 1, 1, 1.0]   # opponent's 6 point
    assert e[196] == 1 and e[197] == 0 and e[192:196].sum() == 0
    assert e.sum() == pytest.approx(2 * (2 + 4 + 3 + 4) + 1)
    q = make({6: 7, 1: 1}, {20: 1}, bar=2, obar=1)
    eq = encode(q, False)
    assert eq[5 * 4 + 3] == pytest.approx(2.0)
    assert eq[192] == 1.0 and eq[193] == 0.5 and eq[194] == pytest.approx(5 / 15)
    assert eq[195] == pytest.approx(13 / 15) and eq[196] == 0 and eq[197] == 1
    batch = random_positions(3, seed=2)[:50]
    E = encode_batch(batch)
    assert E.shape == (50, 198)
    F = encode_batch([flip(x) for x in batch], False)
    perm = list(range(96, 192)) + list(range(96)) + [193, 192, 195, 194, 197, 196]
    assert np.array_equal(E, F[:, perm])
    assert np.array_equal(E[7], encode(batch[7]))


# ------------------------------------------------- review regressions / edge cases

def synthetic_position(rng: random.Random, kind: str) -> tuple:
    """Random legal position: 'bar' (2-3 on the bar), 'bearoff' (12-14 off, stragglers 7-12), 'any'."""
    p = [0] * 28
    if kind == "bar":
        p[0] = rng.randint(2, 3)
        spots = range(1, 25)
    elif kind == "bearoff":
        p[26] = rng.randint(12, 14)
        spots = range(1, 13)
    else:
        p[0], p[26] = rng.randint(0, 1), rng.randint(0, 4)
        spots = range(1, 25)
    for _ in range(15 - p[0] - p[26]):
        p[rng.choice(spots)] += 1
    free = [i for i in range(1, 25) if p[i] == 0]
    p[25], p[27] = rng.randint(0, 2), rng.randint(0, 3)
    for _ in range(15 - p[25] - p[27]):
        q = rng.choice(free)
        p[q] -= 1
    return tuple(p)


def apply_id(pos, mid):
    """Re-apply a notation id ('13/7*(2) bar/22 6/off') to a position, independently of movegen."""
    p = list(pos)
    if mid == "pass":
        return tuple(p)
    parts = mid.split()
    for part in sorted(parts, key=lambda x: "*" not in x):   # hits land first on their point
        n = 1
        if part.endswith(")"):
            part, n = part[:-1].split("(")
            n = int(n)
        src, dst = part.split("/")
        hit = dst.endswith("*")
        dst = dst.rstrip("*")
        for _ in range(n):
            if src == "bar":
                p[0] -= 1
            else:
                p[int(src)] -= 1
            if dst == "off":
                p[26] += 1
            else:
                t = int(dst)
                if hit and p[t] == -1:
                    p[t] = 0
                    p[25] += 1
                p[t] += 1
    return tuple(p)


def test_reference_synthetic_both_die_orders():
    rng = random.Random(11)
    all_rolls = [(a, b) for a in range(1, 7) for b in range(1, 7)]
    n = 0
    for kind in ("bar", "bearoff", "any"):
        for _ in range(60):
            p = synthetic_position(rng, kind)
            assert checker_counts(p) == (15, 15)
            for d1, d2 in rng.sample(all_rolls, 8):
                got = afterstates(p, d1, d2)
                assert len(got) == len(set(got))
                assert set(got) == ref_afterstates(p, d1, d2), (p, d1, d2)
                assert legal_moves(p, d1, d2) == legal_moves(p, d1, d2)
                n += 1
    assert n == 3 * 60 * 8


def test_ids_reapply_to_afterstate():
    rng = random.Random(5)
    positions = [synthetic_position(rng, k) for k in ("bar", "bearoff", "any") for _ in range(30)]
    positions += random_positions(3, seed=6)[::10]
    for p in positions:
        for d1, d2 in [(6, 5), (4, 4), (2, 1), (1, 1), (6, 6), (3, 5)]:
            for mid, after in legal_moves(p, d1, d2):
                assert apply_id(p, mid) == after, (p, d1, d2, mid)


def test_doubles_entry_partial_play():
    # 2 on the bar, 21 open but 17 and 13 blocked: only the two entries are playable
    p = make({}, {17: 2, 13: 2, 1: 11}, bar=2)
    assert ids(p, 4, 4) == ["bar/21(2)"]
    # 3 on the bar, 21 and 17 open: three entries + one more four (chain merged)
    q = make({}, {13: 2, 1: 13}, bar=3)
    assert ids(q, 4, 4) == ["bar/21(2) bar/17"]
    assert afterstates(q, 4, 4)[0][21] == 2 and afterstates(q, 4, 4)[0][17] == 1
    # entry point closed: pass, afterstate = position
    r = make({6: 12}, {21: 2, 1: 13}, bar=3)
    assert legal_moves(r, 4, 4) == [("pass", r)]


def test_gammon_backgammon_with_doubles_bearoff():
    bg3 = make({2: 2, 1: 2}, {20: 14}, obar=1)          # loser 0 off, one on the bar
    mv = legal_moves(bg3, 2, 2)
    assert len(mv) == 1 and win_points(mv[0][1]) == 3
    g2 = make({2: 2, 1: 2}, {20: 15})                   # loser 0 off, nothing in our home
    assert win_points(legal_moves(g2, 2, 2)[0][1]) == 2
    s1 = make({2: 2, 1: 2}, {20: 14})                   # loser has one off
    assert win_points(legal_moves(s1, 2, 2)[0][1]) == 1


def test_session_from_numpy_position_is_json_safe():
    s = BackgammonSession(0, position=np.array(initial_position(), dtype=np.int64))
    assert all(type(v) is int for v in s.pos)
    json.dumps(s.observation())
    for o in s.legal_options():
        assert all(type(v) is int for v in o.payload)
    with pytest.raises(ValueError):
        BackgammonSession(0, position=initial_position()[:27])
    with pytest.raises(ValueError):
        BackgammonSession(0, position=(1,) + initial_position()[1:])


def test_observation_json_through_pass_hit_and_done():
    # pass: mover on the bar against a closed board
    closed = make({13: 14}, {19: 2, 20: 2, 21: 2, 22: 2, 23: 2, 24: 2, 10: 3}, bar=1)
    s = BackgammonSession(0, position=closed, dice_sequence=[(6, 1), (2, 1)])
    o = s.observation()
    json.dumps(o)
    assert [x["id"] for x in o["options"]] == ["pass"]
    s.step("pass", 0.0)
    json.dumps(s.observation())
    # hit
    h = make({13: 15}, {10: 1, 20: 14})
    s = BackgammonSession(0, position=h, dice_sequence=[(3, 1)])
    s.step("13/12 13/10*", 0.0)
    o = s.observation()
    json.dumps(o)
    assert o["bar_mover"] == 1                          # opponent now on roll, on the bar
    # done: options empty, step raises
    s = BackgammonSession(0, position=make({1: 1}, {20: 15}), dice_sequence=[(2, 1)])
    s.step("1/off", 0.0)
    o = s.observation()
    json.dumps(o)
    assert s.done and o["done"] and o["options"] == [] and s.legal_options() == []
    with pytest.raises(RuntimeError):
        s.step(None, 0.0)


def test_legal_moves_cached_matches():
    for p in random_positions(2, seed=8)[::9]:
        for d in [(6, 5), (5, 6), (3, 3)]:
            assert list(bg.legal_moves_cached(p, *d)) == legal_moves(p, *d)
    assert len(bg._MOVES_CACHE) <= bg._MOVES_CACHE_MAX
