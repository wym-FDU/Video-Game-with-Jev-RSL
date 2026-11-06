"""Tests for the Tetris System One (Jev) engine and the deep System-Two search."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from jev_arena.engines.jev_tetris import PIECE_IDX, JevTetris, JevTetrisModel, NumpyJev
from jev_arena.engines.heuristic_tetris import tetris_action_scores
from jev_arena.engines.search_tetris import TetrisSearch
from jev_arena.engines.search_tetris_deep import TetrisDeepSearch, bag_remaining, next_piece_dist
from jev_arena.games.tetris import (HEALTH_LEVELS, PIECES, TetrisSession, options_from_state,
                                    play_episode, rows_from_strings, tetris_questions)
from jev_arena.games.tetris_features import placement_features, state_features
from jev_arena.jev import ChoiceAnswer, DecisionEngine, NoulAnswer, ScoreAnswer, Timer


def _session(seed=1, n=6):
    s = TetrisSession(seed, realtime=False)
    for _ in range(n):
        s.step(s.legal_options()[-1].id, 0.0)
    return s


def _state(s):
    st = s.observation()
    st["_session"] = s
    return st


@pytest.mark.parametrize("act", ["relu", "silu"])
def test_numpy_forward_matches_torch(act):
    m = JevTetrisModel(act=act, seed=3)
    net = NumpyJev(m)
    s = _session()
    f = placement_features([o.payload for o in s.legal_options()])
    ft = torch.tensor(f, dtype=torch.float32)
    with torch.no_grad():
        u = m.utilities(ft[None], torch.tensor([PIECE_IDX[s.preview]]))[0].numpy()
        dl, hl = m.board_heads(torch.tensor(state_features(s.rows), dtype=torch.float32)[None],
                               torch.tensor([PIECE_IDX[s.current]]), torch.tensor([PIECE_IDX[s.preview]]))
        v = m.value(ft).numpy()
    assert np.allclose(net.utilities(f, PIECE_IDX[s.preview]), u, atol=1e-5)
    d, h = net.board_heads(s.rows, PIECE_IDX[s.current], PIECE_IDX[s.preview])
    assert d == pytest.approx(torch.sigmoid(dl).item(), abs=1e-6)
    assert np.allclose(h, torch.softmax(hl, -1)[0].numpy(), atol=1e-6) and h.sum() == pytest.approx(1)
    assert np.allclose(net.value(f), v, atol=1e-4)
    assert np.allclose(net.q_value(f), f[:, -1] + net.value(f))


def test_save_load_roundtrip_and_typed_answers():
    m = JevTetrisModel(seed=0)
    d = m.to_dict()
    assert set(d) >= {"config", "state_dict"}
    m2 = JevTetrisModel.from_dict(d)
    s = _session()
    st = _state(s)
    qs = tetris_questions(st)
    r1, r2 = JevTetris(m).decide(st, qs), JevTetris(d).decide(st, qs)
    assert r1.answers["action"].probabilities == r2.answers["action"].probabilities
    assert isinstance(JevTetris(m2), DecisionEngine)
    a, dn, h = r1.answers["action"], r1.answers["danger"], r1.answers["health"]
    assert isinstance(a, ChoiceAnswer) and isinstance(dn, NoulAnswer) and isinstance(h, ScoreAnswer)
    assert a.choice in qs["action"].options and set(a.probabilities) == set(qs["action"].options)
    assert sum(a.probabilities.values()) == pytest.approx(1) and 0 <= a.confidence <= 1
    assert 0 < dn.noul < 1 and set(h.probabilities) == set(HEALTH_LEVELS)
    assert r1.meta["native"] == {"action": True, "danger": True, "health": True}


def test_temperature_and_sampling():
    m = JevTetrisModel(seed=0)
    st = _state(_session())
    qs = tetris_questions(st, ("action",))
    hot, cold = (JevTetris(m, temperature=t).decide(st, qs).answers["action"] for t in (100.0, 1e-6))
    assert cold.confidence > hot.confidence and max(cold.probabilities.values()) > 0.99
    e1, e2 = JevTetris(m, temperature=100.0, sample=True, seed=5), JevTetris(m, temperature=100.0, sample=True, seed=5)
    c1 = [e1.decide(st, qs).choice() for _ in range(20)]
    assert c1 == [e2.decide(st, qs).choice() for _ in range(20)] and len(set(c1)) > 1


def test_no_options_and_fallback_state():
    m = JevTetrisModel(seed=0)
    s = _session()
    st = s.observation()                       # no _session: options rebuilt from rows
    r = JevTetris(m).decide(st, tetris_questions(st))
    assert r.answers["action"].choice in {o["id"] for o in st["options"]}
    st2 = dict(st, rows=rows_from_strings(["#########."] * 22), options=[])
    r2 = JevTetris(m).decide(st2, tetris_questions(st2))
    assert r2.answers["action"].choice is None


def test_jev_decide_latency():
    eng = JevTetris(JevTetrisModel(seed=0))
    r = play_episode(eng, 3, realtime=False, max_pieces=60)
    lat = np.array(r["latencies"][3:])
    assert np.median(lat) < 1.0, np.median(lat)          # target < 0.5 ms on M4 (measured ~0.15)


# ------------------------------------------------------------- deep search

def test_bag_remaining_matches_session():
    s = TetrisSession(11, realtime=False, max_pieces=300)
    hits = 0
    while not s.done and s.pieces < 120:
        rem = bag_remaining(s.history, s.preview)
        nxt = s.queue[1] if len(s.queue) > 1 else None
        if nxt is not None:
            assert nxt in rem
            hits += 1
        n = len(s.history) + 1
        assert len(rem) == (7 if n % 7 == 0 else 7 - (n % 7))
        dist = next_piece_dist(_state(s))
        assert set(dist) == set(rem) and sum(dist.values()) == pytest.approx(1)
        opts = s.legal_options()
        s.step(opts[int(np.argmax(tetris_action_scores(opts)))].id, 0.0)
    assert hits > 50
    assert set(next_piece_dist({"preview": "I"})) == set(PIECES)
    assert next_piece_dist({"preview": "I", "bag_remaining": "SZ"}) == {"S": 0.5, "Z": 0.5}


def test_deep_search_answers_and_ordering():
    s = _session(4, 10)
    st = _state(s)
    eng = TetrisDeepSearch(beam1=4, beam2=3)
    with Timer() as t:
        r = eng.decide(st, tetris_questions(st))
    a = r.answers["action"]
    assert a.choice in st["_session"]._by_id or a.choice in {o["id"] for o in st["options"]}
    assert r.meta["native"]["action"] and not r.meta["native"]["danger"] and r.meta["leaves"] > 0
    opts = options_from_state(st)
    sc, _ = eng.action_scores(opts, s.preview, next_piece_dist(st))
    assert np.all(np.isfinite(sc)) and t.ms < 2000
    el1 = tetris_action_scores(opts)
    beam = np.argsort(-el1, kind="stable")[:4]
    out = np.setdiff1d(np.arange(len(opts)), beam)
    assert sc[beam].min() > sc[out].max()                  # searched options rank above the rest


def _brute_deep(pl, preview, dist):
    """Unpruned current -> preview -> E[next] -> max, written independently of the engine."""
    from jev_arena.engines.search_tetris_deep import _el_first
    from jev_arena.games.tetris import enumerate_placements
    from jev_arena.games.tetris_features import EL_W, board_features

    def leaf(c):
        return float(board_features(np.array([c.rows], dtype=np.int64), np.array([c.landing]),
                                    np.array([c.eroded]), np.array([c.lines]))[0, :6] @ EL_W)
    best = -np.inf
    for b in enumerate_placements(pl.rows, preview):
        if b.topout:
            continue
        ev = sum(w * max(leaf(c) - (1e6 if c.topout else 0.0) for c in enumerate_placements(b.rows, p))
                 for p, w in dist.items())
        best = max(best, _el_first(b) + ev)
    return _el_first(pl) + best


def test_deep_search_matches_brute_force_with_unlimited_beams():
    s = _session(4, 10)
    opts = options_from_state(_state(s))
    dist = {"I": 0.5, "T": 0.25, "S": 0.25}
    sc, _ = TetrisDeepSearch(beam1=10 ** 6, beam2=10 ** 6).action_scores(opts, s.preview, dist)
    el1 = tetris_action_scores(opts)
    for i in np.argsort(-el1)[:2]:
        assert sc[i] == pytest.approx(_brute_deep(opts[i].payload, s.preview, dist), rel=1e-9, abs=1e-9)


def test_deep_search_value_fn_and_topout():
    rows = rows_from_strings(["####.#####"] * 18)
    st = {"rows": rows, "current": "I", "preview": "O", "pieces": 0}
    for e in (TetrisDeepSearch(beam1=3, beam2=2), TetrisDeepSearch(beam1=3, beam2=2,
                                                                  value_fn=lambda f: -f[:, 4])):
        r = e.decide(st, tetris_questions({"options": [{"id": o.id, "label": o.label}
                                                       for o in options_from_state(st)]}, ("action",)))
        assert r.answers["action"].choice == "r1x4"          # vertical I into the well clears 4


@pytest.mark.slow
def test_deep_search_stronger_than_two_ply_on_bench():
    from jev_arena.rsl.tetris_rsl import bench_episode
    seeds = range(4)
    deep = np.mean([bench_episode(TetrisDeepSearch(), s)["lines"] for s in seeds])
    two = np.mean([bench_episode(TetrisSearch(), s)["lines"] for s in seeds])
    assert deep > two
