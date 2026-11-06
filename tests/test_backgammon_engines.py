"""Backgammon baseline engines: heuristic (1-ply) and 2-ply expectimax search."""
from __future__ import annotations

import json
import random
import statistics
import time

import numpy as np
import pytest

from jev_arena.games.backgammon import (ROLLS, BackgammonSession, afterstates, flip,
                                        initial_position, legal_moves, make_questions, play_game,
                                        play_match, win_points)
from jev_arena.engines.heuristic_backgammon import (BackgammonHeuristic, afterstate_score,
                                                    flip_batch, heuristic_value)
from jev_arena.engines.search_backgammon import BackgammonSearch, expectimax2
from jev_arena.jev import ChoiceAnswer, DecisionResult, NoulAnswer, ScoreAnswer, choice_answer


class LocalRandom:
    """Tiny uniform policy for tests (the shared random engine lives elsewhere)."""
    name = "local_random"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def decide(self, state, questions):
        ids = list(questions["action"].options)
        c = self.rng.choice(ids)
        return DecisionResult({"action": choice_answer(ids, [float(i == c) for i in ids])},
                              self.name, 0.0)


def _check_answer(res, ids):
    a = res.answers["action"]
    assert isinstance(a, ChoiceAnswer) and a.choice in ids
    assert list(a.probabilities) == list(ids)
    assert sum(a.probabilities.values()) == pytest.approx(1.0)
    assert 0.0 <= a.confidence <= 1.0
    assert isinstance(res.answers["win"], NoulAnswer) and res.answers["win"].noul == 0.5
    assert isinstance(res.answers["outcome"], ScoreAnswer)
    assert res.meta["native"] == {"action": True, "win": False, "outcome": False}


@pytest.mark.parametrize("engine", [BackgammonHeuristic(), BackgammonSearch()])
def test_answers_valid_from_json_observation(engine):
    s = BackgammonSession(11)
    opts = s.legal_options()
    ids = [o.id for o in opts]
    obs = s.observation()
    res = engine.decide(obs, make_questions(opts))
    _check_answer(res, ids)
    # a JSON round-trip (cold path, e.g. a logged state) gives the same answer
    again = engine.decide(json.loads(json.dumps(obs)), make_questions(opts))
    _check_answer(again, ids)
    assert again.choice() == res.choice()
    assert again.answers["action"].probabilities == pytest.approx(res.answers["action"].probabilities)


class Inspect(BackgammonHeuristic):
    """Records every state it is given (as JSON) to check what play_game exposes."""

    def __init__(self):
        super().__init__(name="inspect")
        self.seen: list[str] = []

    def decide(self, state, questions):
        self.seen.append(json.dumps(state))                 # raises if not JSON-serialisable
        assert [o["id"] for o in state["options"]] == list(questions["action"].options)
        return super().decide(state, questions)


def test_play_game_state_is_plain_json():
    e = Inspect()
    play_game([e, BackgammonHeuristic()], seed=3)
    assert e.seen and all("_session" not in json.loads(x) for x in e.seen)


def test_play_game_engines_cannot_reach_dice_rng():
    class Peek(BackgammonHeuristic):
        def decide(self, state, questions):
            assert all(not hasattr(v, "_rng") for v in state.values())
            return super().decide(state, questions)

    r = play_game([Peek(), Peek()], seed=3)
    assert r["winner"] in (0, 1)


def test_heuristic_opening_sanity():
    h = BackgammonHeuristic()
    p = initial_position()
    for roll, best in [((3, 1), "8/5 6/5"), ((6, 1), "13/7 8/7"), ((4, 2), "8/4 6/4")]:
        mv = legal_moves(p, *roll)
        sc = h.scores([a for _, a in mv])
        assert mv[int(np.argmax(sc))][0] == best


def test_value_conventions():
    p = initial_position()
    # symmetric start: value for side to move equals minus the opponent's afterstate view
    assert heuristic_value(np.array([p]))[0] == pytest.approx(-afterstate_score(np.array([p]))[0])
    batch = np.array([a for _, a in legal_moves(p, 6, 5)], dtype=np.int16)
    assert np.array_equal(flip_batch(flip_batch(batch)), batch)


def _zero(x):
    return np.zeros(len(x))


def _opp_finish_equity(a):
    """Exact -sum_r w_r * (opponent's best immediate win) for afterstate a."""
    b = flip(a)
    return -sum(w * max(map(win_points, afterstates(b, d1, d2))) for d1, d2, w in ROLLS)


def test_expectimax_terminal_and_pass():
    # mover bears off the last checker: equity = points won, no search needed
    win = [0] * 28
    win[26], win[19] = 15, -15
    assert expectimax2([tuple(win)])[0] == 2.0
    # ordinary position: all 21 rolls x replies evaluated; finite and in range
    eq = expectimax2([a for _, a in legal_moves(initial_position(), 3, 1)])
    assert np.all(np.isfinite(eq)) and np.all(np.abs(eq) <= 3.0)
    # mover must pass (closed board); the pass afterstate is searched like any other
    p = [0] * 28
    p[0], p[13] = 1, 14
    for q in (19, 20, 21, 22, 23, 24):
        p[q] = -2
    p[10] = -3
    mv = legal_moves(tuple(p), 6, 1)
    assert [m for m, _ in mv] == ["pass"]
    v = expectimax2([mv[0][1]], _zero)[0]
    assert v == 0.0                                   # opponent cannot finish, zero leaves


def test_expectimax_opponent_finishes_from_outside_home():
    # review bug 1: opponent (to roll in flip(a)) has 14 off and one checker on point 7
    b = [0] * 28
    b[26], b[7], b[20] = 14, 1, -15
    a = flip(tuple(b))
    assert max(map(win_points, afterstates(tuple(b), 6, 5))) == 2
    want = _opp_finish_equity(a)
    assert want == pytest.approx(-1.2777777, abs=1e-6)
    assert expectimax2([a], _zero)[0] == pytest.approx(want)
    # only 6-6 finishes from 12 and 7 (both outside home): 12/6/off 7/1/off
    c = [0] * 28
    c[26], c[7], c[12], c[20] = 13, 1, 1, -15
    a2 = flip(tuple(c))
    assert max(map(win_points, afterstates(tuple(c), 6, 6))) == 2
    assert expectimax2([a2], _zero)[0] == pytest.approx(_opp_finish_equity(a2))
    assert expectimax2([a2], _zero)[0] == pytest.approx(-2.0 / 36)


def test_expectimax_opponent_finish_brute_force():
    """Exact terminal handling on random late bear-offs: zero value_fn leaves only wins."""
    rng = random.Random(3)
    for _ in range(200):
        b = [0] * 28
        b[26] = rng.randint(10, 14)
        for _ in range(15 - b[26]):
            b[rng.randint(1, 12)] += 1
        b[20] = -15
        a = flip(tuple(b))
        assert expectimax2([a], _zero)[0] == pytest.approx(_opp_finish_equity(a))


def test_search_top_k_pruning():
    s = BackgammonSearch(top_k=3)
    afters = [a for _, a in legal_moves(initial_position(), 2, 1)]
    eq = s.equities(afters)
    assert np.all(np.isfinite(eq)) and len(eq) == len(afters)
    full = BackgammonSearch().equities(afters)
    kept = np.argsort(-afterstate_score(np.array(afters)), kind="stable")[:3]
    assert np.allclose(eq[kept], full[kept])
    rest = np.setdiff1d(np.arange(len(afters)), kept)
    assert eq[rest].max() < eq[kept].min() and s.last_searched == 3


def _wide_doubles_session(move_time_ms):
    """4-4 with ~1900 legal afterstates (worst case for 2-ply search)."""
    p = (0, -1, 0, 0, -1, 1, 1, -1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 12)
    s = BackgammonSession(0, position=p, move_time_ms=move_time_ms, dice_sequence=[(2, 1)])
    s.dice, s._opts = (4, 4), None                    # opening rolls cannot be doubles
    return s


@pytest.mark.parametrize("clock", [250.0, 1000.0])
def test_search_respects_move_clock(clock):
    s = _wide_doubles_session(clock)
    opts = s.legal_options()
    assert s.dice == (4, 4) and len(opts) > 1000
    eng = BackgammonSearch()
    t0 = time.perf_counter()
    res = eng.decide(s.observation(), make_questions(opts))
    ms = (time.perf_counter() - t0) * 1e3
    print(f"clock {clock}: {len(opts)} options, searched {res.meta['searched']}, {ms:.0f} ms")
    assert ms < clock and res.meta["budget_ms"] == 0.5 * clock
    assert res.meta["truncated"] and 0 < res.meta["searched"] < len(opts)
    _check_answer(res, [o.id for o in opts])
    info = s.step(res.choice(), ms)
    assert info.info["reason"] == "ok"


def test_search_budget_prefix_matches_full_search():
    s = BackgammonSession(2, move_time_ms=None)
    afters = [o.payload for o in s.legal_options()]
    full = BackgammonSearch().equities(afters)
    eng = BackgammonSearch(max_ms=1e9, chunk=3)       # budgeted path, but enough time for all
    part = eng.equities(afters, eng.budget_ms({"move_time_ms": None}))
    assert eng.last_searched == len(afters) and np.allclose(part, full)
    tiny = BackgammonSearch(max_ms=0.0, chunk=2)      # always searches the first chunk
    eq = tiny.equities(afters, 0.0)
    assert tiny.last_searched == min(2, len(afters)) and np.all(np.isfinite(eq))


def test_play_game_records():
    r = play_game([BackgammonHeuristic(), LocalRandom(1)], seed=3)
    assert r["winner"] in (0, 1) and r["points"] in (1, 2, 3)
    assert len(r["latencies"][0]) > 0 and r["reasons"]["ok"] > 0
    assert set(r["reasons"]) <= {"ok", "forced"}


def test_sim_latency_hook_forfeits():
    class Slow(BackgammonHeuristic):
        def decide(self, state, questions):
            res = super().decide(state, questions)
            res.meta["sim_latency_ms"] = 5000.0
            return res

    r = play_game([Slow(), LocalRandom(2)], seed=4, move_time_ms=1000.0)
    assert r["reasons"]["deadline_missed"] == len(r["latencies"][0]) > 0
    assert all(v == 5000.0 for v in r["latencies"][0])


def test_heuristic_beats_random():
    m = play_match(BackgammonHeuristic(), LocalRandom(0), seed=100, n_games=200,
                   move_time_ms=None, ask_heads=False)
    print(f"heuristic vs random: win {m['win_rate0']:.3f} ppg {m['ppg0']:.3f} "
          f"{m['mean_ms0']:.3f} ms/decision")
    assert m["win_rate0"] > 0.8


def test_search_beats_random():
    m = play_match(BackgammonSearch(top_k=8), LocalRandom(5), seed=900, n_games=40,
                   move_time_ms=None, ask_heads=False)
    assert m["win_rate0"] > 0.85


def test_search_vs_heuristic_smoke():
    """Smoke test + latency report only. The search edge over 1-ply (~+0.1-0.2 ppg) needs
    ~1000 paired games to resolve, so strength is measured in experiments, not here."""
    m = play_match(BackgammonSearch(), BackgammonHeuristic(), seed=500, n_games=60,
                   move_time_ms=None, ask_heads=False)
    lat = [v for g in m["games"] for v in g["lat0"]]
    print(f"search2 vs heuristic: win {m['win_rate0']:.3f} ppg {m['ppg0']:.3f} "
          f"{statistics.mean(lat):.1f} ms/decision (median {statistics.median(lat):.1f}, "
          f"max {max(lat):.1f})")
    assert m["wins0"] + m["wins1"] + m["draws"] == 60 and m["win_rate0"] > 0.35
