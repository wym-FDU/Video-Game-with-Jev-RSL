"""Tests for the Backgammon System-One (Jev) net and engine."""
from __future__ import annotations

import time

import numpy as np
import pytest

from jev_arena.engines.heuristic_backgammon import flip_batch
from jev_arena.engines.jev_backgammon import (EQUITY, JevBackgammon, JevBackgammonModel,
                                              encode_afterstates, jev_search, td_lambda_targets,
                                              value_fn)
from jev_arena.engines.random_engine import RandomEngine
from jev_arena.games.backgammon import (OUTCOME_LEVELS, BackgammonSession, initial_position,
                                        make_questions, play_game)
from jev_arena.games.bg_encoding import encode_batch
from jev_arena.jev import ChoiceAnswer, NoulAnswer, ScoreAnswer


def _random_positions(n: int, seed: int = 0) -> np.ndarray:
    r = np.random.default_rng(seed)
    p = r.integers(-15, 16, (n, 28))
    p[:, [0, 25, 26, 27]] = r.integers(0, 16, (n, 4))
    return p


def test_fast_encoder_matches_reference():
    p = _random_positions(300)
    assert np.allclose(encode_afterstates(p), encode_batch(p, x_to_move=False))
    s = BackgammonSession(3)
    afters = [o.payload for o in s.legal_options()]
    assert np.array_equal(encode_afterstates(np.array(afters)), encode_batch(afters, False))


def test_td_lambda_targets_terminal_and_truncated():
    Y = np.array([[0.1, 0.1, 0.3, 0.3, 0.1, 0.1], [0.0, 0.2, 0.2, 0.4, 0.1, 0.1]])
    z = np.eye(6)[3]                      # final mover wins a single game
    G = td_lambda_targets(Y, z, 0.7)
    assert np.allclose(G[1], z[::-1])     # loser's last afterstate -> "lose"
    assert np.allclose(G[0], (0.3 * Y[1] + 0.7 * G[1])[::-1])
    Gt = td_lambda_targets(Y, None, 0.5)
    assert np.allclose(Gt[1], Y[1]) and np.allclose(Gt[0], Y[1][::-1])
    G0 = td_lambda_targets(Y, z, 0.0)
    assert np.allclose(G0[0], Y[1][::-1])  # TD(0): one-step bootstrap


@pytest.mark.parametrize("act", ["sigmoid", "silu"])
def test_td_update_is_cross_entropy_gradient(act, monkeypatch):
    import jev_arena.engines.jev_backgammon as jb
    m = JevBackgammonModel(hidden=8, activation=act, init_scale=0.5)
    for k in ("W1", "b1", "W2", "b2"):
        setattr(m, k, getattr(m, k).astype(np.float64))
    r = np.random.default_rng(1)
    X, G = r.random((5, 198)), r.dirichlet(np.ones(6), 5)
    monkeypatch.setattr(jb, "td_lambda_targets", lambda Y, z, lam: G)
    a, h, p = m.forward(X)
    w0 = {k: getattr(m, k).copy() for k in ("W1", "b1", "W2", "b2")}
    m.td_update(X, a, h, p, None, 1e-3, 0.7)
    g = (w0["W1"] - m.W1) / 1e-3
    for k, v in w0.items():
        setattr(m, k, v)

    def loss() -> float:
        return float(-(G * np.log(m.forward(X)[2])).sum())
    for i, j in [(3, 2), (100, 7), (197, 0)]:
        e = 1e-6
        m.W1[i, j] += e; l1 = loss(); m.W1[i, j] -= 2 * e; l0 = loss(); m.W1[i, j] += e
        assert (l1 - l0) / (2 * e) == pytest.approx(g[i, j], rel=1e-4, abs=1e-9)


def test_perspective_conventions():
    m = JevBackgammonModel(seed=2)
    p = _random_positions(20, 5).astype(np.int16)
    p[:, 26] = np.minimum(p[:, 26], 14)
    assert np.allclose(m.position_value(p), -m.equity(flip_batch(p)))
    assert value_fn(m)(p).shape == (20,)
    pr = m.outcome_probs(p)
    assert np.allclose(pr.sum(1), 1.0, atol=1e-5)
    assert np.allclose(m.equity(p), pr @ EQUITY)
    win = list(initial_position())
    win[1:25] = [0] * 24
    win[26], win[27] = 15, 0
    win[24] = -15                                  # opponent none off, in their own home: gammon
    assert m.equity([win])[0] == 2.0
    win[24], win[1] = 0, -15                       # opponent in the winner's home board: bg
    assert m.equity([win])[0] == 3.0
    win[1], win[24], win[27] = 0, -14, 1
    assert m.equity([win])[0] == 1.0


def test_engine_answers_and_payload_roundtrip():
    m = JevBackgammonModel(seed=4)
    eng = JevBackgammon(m)
    s = BackgammonSession(11)
    opts = s.legal_options()
    res = eng.decide(s.observation(), make_questions(opts))
    act, win, out = res.answers["action"], res.answers["win"], res.answers["outcome"]
    assert isinstance(act, ChoiceAnswer) and act.choice in {o.id for o in opts}
    assert sum(act.probabilities.values()) == pytest.approx(1.0)
    assert act.probabilities[act.choice] == max(act.probabilities.values())
    assert isinstance(win, NoulAnswer) and 0.0 <= win.noul <= 1.0
    assert isinstance(out, ScoreAnswer) and list(out.probabilities) == list(OUTCOME_LEVELS)
    assert win.noul == pytest.approx(sum(out.probabilities[k] for k in OUTCOME_LEVELS[3:]))
    m2 = JevBackgammonModel.from_payload(m.to_payload())
    assert eng.decide(s.observation(), make_questions(opts)).answers["action"].probabilities == \
        JevBackgammon(m2).decide(s.observation(), make_questions(opts)).answers["action"].probabilities
    samp = JevBackgammon(m, temperature=10.0, sample=True, seed=0)
    picks = {samp.decide(s.observation(), make_questions(opts)).choice() for _ in range(30)}
    assert len(picks) > 1


def test_engine_plays_full_games_and_is_fast():
    eng = JevBackgammon(JevBackgammonModel(seed=0))
    r = play_game((eng, RandomEngine(1)), 7, move_time_ms=None)
    assert r["end"] == "finished" and r["latencies"][0]
    lat = []
    s = BackgammonSession(21)
    for _ in range(60):
        if s.done:
            break
        opts = s.legal_options()
        st, qs = s.observation(), make_questions(opts)
        t = time.perf_counter()
        res = eng.decide(st, qs)
        lat.append((time.perf_counter() - t) * 1e3)
        s.step(res.choice(), 0.0)
    assert np.median(lat) < 2.0                    # target < 1 ms; slack for loaded CI machines


def test_jev_2ply_search_valid():
    eng = jev_search(JevBackgammonModel(seed=0), time_fraction=None)
    assert eng.name == "jev-2ply"
    s = BackgammonSession(5)
    opts = s.legal_options()
    res = eng.decide(s.observation(), make_questions(opts))
    assert res.choice() in {o.id for o in opts}
