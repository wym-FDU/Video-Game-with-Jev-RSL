"""Baseline Tetris engines: typed answers, strength, timing."""
import time

import numpy as np
import pytest

from jev_arena.engines.heuristic import TetrisElTetris
from jev_arena.engines.random_engine import RandomEngine
from jev_arena.engines.search_tetris import TetrisSearch
from jev_arena.games.tetris import (TetrisSession, enumerate_placements, options_from_state, play_episode,
                                    rows_from_strings, tetris_questions)
from jev_arena.games.tetris_features import feature_names
from jev_arena.engines.random_engine import neutral_answer
from jev_arena.jev import Choice, ChoiceAnswer, DecisionEngine, NoulAnswer, ScoreAnswer

HOLES, MAX_H, LINES = (feature_names.index(n) for n in ("holes", "max_height", "lines"))


def _state(seed=0):
    s = TetrisSession(seed)
    obs = s.observation()
    qs = tetris_questions(obs)
    return s, obs, qs


@pytest.mark.parametrize("engine", [RandomEngine(1), TetrisElTetris(), TetrisSearch()])
def test_typed_answers(engine):
    assert isinstance(engine, DecisionEngine)
    s, obs, qs = _state()
    for state in (dict(obs, _session=s), obs):                 # with and without session
        res = engine.decide(state, qs)
        a = res.answers["action"]
        assert isinstance(a, ChoiceAnswer) and a.choice in qs["action"].options
        assert sum(a.probabilities.values()) == pytest.approx(1.0)
        assert isinstance(res.answers["danger"], NoulAnswer) and res.answers["danger"].noul == 0.5
        h = res.answers["health"]
        assert isinstance(h, ScoreAnswer) and h.score == pytest.approx(2.0)
        assert res.meta["native"]["danger"] is False and res.meta["native"]["health"] is False
        assert res.latency_ms >= 0


def test_random_engine_seeded_and_tops_out():
    a = play_episode(RandomEngine(3), 0, realtime=False)
    b = play_episode(RandomEngine(3), 0, realtime=False)
    assert a["pieces"] == b["pieces"] and a["topped_out"] and a["pieces"] < 100


def test_random_engine_generic():
    from jev_arena.jev import Choice, Noul
    res = RandomEngine(0).decide({"options": [{"id": "x"}, {"id": "y"}]},
                                 {"m": Choice("pick", {}), "w": Noul("white wins")})
    assert res.answers["m"].choice in ("x", "y") and res.answers["w"].noul == 0.5


def test_el_tetris_strong_turn_based():
    lines = [play_episode(TetrisElTetris(), s, questions=("action",), realtime=False)["lines"]
             for s in range(3)]
    assert np.mean(lines) > 100
    assert min(lines) >= 190                                  # 500 pieces -> max 200 lines


def test_search_at_least_as_good_as_one_ply():
    el, se = [], []
    for seed in range(3):
        el.append(play_episode(TetrisElTetris(), seed, questions=("action",),
                               realtime=False, max_pieces=150)["lines"])
        se.append(play_episode(TetrisSearch(), seed, questions=("action",),
                               realtime=False, max_pieces=150)["lines"])
    assert sum(se) >= sum(el)


def test_search_value_fn_hook():
    calls = []

    def vf(F):
        calls.append(F.shape)
        return -F[:, HOLES] - 0.1 * F[:, MAX_H]
    s, obs, qs = _state()
    res = TetrisSearch(value_fn=vf).decide(dict(obs, _session=s), qs)
    assert calls and calls[0][0] == res.meta["leaves"] > 100
    assert res.choice() in qs["action"].options


def test_engine_timing():
    s = TetrisSession(0)
    states = []
    for _ in range(30):
        obs = s.observation()
        states.append((dict(obs, _session=s), tetris_questions(obs, ("action",))))
        s.step(TetrisElTetris().decide(*states[-1]).choice(), 0.0)
        # option cache of the past session is gone -> rebuild from state instead
        states[-1][0].pop("_session")
    el, se = TetrisElTetris(), TetrisSearch()
    t = time.perf_counter()
    for st, q in states:
        el.decide(st, q)
    one_ply = (time.perf_counter() - t) / len(states)
    t = time.perf_counter()
    for st, q in states:
        se.decide(st, q)
    two_ply = (time.perf_counter() - t) / len(states)
    print(f"\nEl-Tetris 1-ply: {1 / one_ply:.0f} decisions/s; 2-ply search: {two_ply * 1e3:.2f} ms/decision")
    assert one_ply < 0.05 and two_ply > one_ply and two_ply < 1.0   # loose: machine-dependent


def _search_state(board, current, preview):
    s = TetrisSession(0, realtime=False)
    s.load_board(rows_from_strings(board), current=current)
    s.preview = preview
    return s, dict(s.observation(), _session=s)


def test_search_value_fn_credits_first_piece_lines():
    # Tetris with I now, O next: a lines-only value must still prefer the Tetris.
    s, st = _search_state(["#########."] * 4, "I", "O")
    opts = options_from_state(st)
    se = TetrisSearch(value_fn=lambda F: F[:, LINES])
    scores, _ = se.action_scores(opts, "O")
    ids = [o.id for o in opts]
    assert scores[ids.index("r1x9")] == 4.0 and ids[int(np.argmax(scores))] == "r1x9"
    assert se.decide(st, tetris_questions(st, ("action",))).choice() == "r1x9"


def test_search_preview_cannot_spawn_scores_penalty():
    # Column 4 blocked up to row 18: a vertical I in column 4 reaches row 21 and
    # blocks the next spawn (cells 3..5 of row 20/21); every other option is fine.
    board = ["....#....."] * 18
    s, st = _search_state(board, "I", "T")
    opts = options_from_state(st)
    for vf in (None, lambda F: -F[:, HOLES]):
        scores, _ = TetrisSearch(value_fn=vf).action_scores(opts, "T")
        bad = [o.id for o, sc in zip(opts, scores) if sc < -1e5]
        assert bad and all(sc > -1e5 for o, sc in zip(opts, scores) if o.id not in bad)
        for o in opts:
            if o.id in bad:
                assert not enumerate_placements(o.payload.rows, "T") or o.payload.topout


def test_neutral_answer_without_options_has_zero_confidence():
    assert neutral_answer(Choice("x", {}), {}).confidence == 0.0
    assert neutral_answer(Choice("x", {"a": "A"})).confidence == 1.0
    assert neutral_answer(Choice("x", {"a": "A", "b": "B"})).confidence == 0.0
