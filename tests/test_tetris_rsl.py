"""Tests for the Tetris RSL plugin: BENCH garbage sessions, labels, buffers, a tiny generation."""
from __future__ import annotations

import numpy as np
import pytest

from jev_arena.engines.heuristic_tetris import TetrisElTetris
from jev_arena.engines.jev_tetris import JevTetrisModel, NumpyJev
from jev_arena.engines.random_engine import RandomEngine
from jev_arena.games.tetris import FULL, H, options_from_state
from jev_arena.rsl.loop import run_rsl
from jev_arena.rsl.store import RunStore
from jev_arena.rsl.tetris_rsl import (BENCH, Buffer, GarbageBench, GarbageSession, TetrisRSLConfig,
                                      TetrisRSLPlugin, bench_episode, ece, make_teacher, outcome_labels,
                                      play_logged, td_targets)


def test_garbage_session_deterministic_and_rising():
    a, b = GarbageSession(7), GarbageSession(7)
    assert a.rows == b.rows and a.current == b.current
    assert all(a.rows[y] != FULL and bin(a.rows[y]).count("1") == 9 for y in range(BENCH.start_rows))
    assert not any(a.rows[BENCH.start_rows:])
    assert not a.realtime and a.max_pieces == BENCH.max_pieces
    for _ in range(BENCH.every):
        a.step(a.legal_options()[0].id, 0.0)
    assert a.garbage_rows == BENCH.start_rows + 1 and bin(a.rows[0]).count("1") == 9
    assert GarbageSession(8).rows != GarbageSession(7).rows


def test_bench_separates_random_and_el_tetris():
    r = [bench_episode(RandomEngine(0), s)["lines"] for s in range(3)]
    e = [bench_episode(TetrisElTetris(), s) for s in range(3)]
    assert np.mean([x["lines"] for x in e]) > np.mean(r) + 10
    assert [x["lines"] for x in e] == [bench_episode(TetrisElTetris(), s)["lines"] for s in range(3)]
    assert all(x["topped_out"] for x in e)            # the pressure is high enough to end episodes
    small = GarbageBench(start_rows=2, every=0, max_pieces=20)
    assert bench_episode(TetrisElTetris(), 0, small)["pieces"] == 20


def test_outcome_labels():
    d, h = outcome_labels(40, True, np.zeros(40))
    assert (d[:10] == 0).all() and (d[10:] == 1).all()            # k = 40 - t <= 30 from t = 10
    assert (h[30:] == 0).all() and (h[10:30] == 1).all() and (h[:10] == 2).all()
    d, h = outcome_labels(40, False, np.ones(40))
    assert (d[:10] == 0).all() and (d[10:] == -1).all() and (h[10:] == -1).all() and (h[:10] == 4).all()
    lines = np.zeros(100)
    lines[::5] = 1                                                 # 6 lines per 30 pieces -> good
    assert outcome_labels(100, False, lines)[1][0] == 3


def test_td_targets():
    lines = np.array([0, 1, 0, 2], float)
    v = np.array([10, 20, 30, 40], float)
    t = td_targets(lines, v, topped_out=True, n_step=2, gamma=0.5)
    assert t[0] == pytest.approx(1 + 0.5 * 0 + 0.25 * 30)
    assert t[2] == pytest.approx(2.0) and t[3] == 0.0           # top-out: no bootstrap at the end
    t2 = td_targets(lines, v, topped_out=False, n_step=2, gamma=0.5)
    assert t2[2] == pytest.approx(2 + 0.5 * 40) and t2[3] == pytest.approx(40)
    # t + n_step == n - 1 in a topped-out episode: the window ends ON the terminal afterstate
    t3 = td_targets(lines, v, topped_out=True, n_step=3, gamma=0.5)
    assert t3[0] == pytest.approx(1 + 0 + 0.25 * 2)
    assert td_targets(lines, v, topped_out=False, n_step=3, gamma=0.5)[0] == pytest.approx(1.5 + 0.125 * 40)
    big = td_targets(np.zeros(100), np.full(100, 50.0), topped_out=True)
    assert (big[79:] == 0).all() and big[78] > 0


def test_ece():
    assert ece(np.array([0.9, 0.9]), np.array([1, 1])) == pytest.approx(0.1)
    assert ece(np.array([]), np.array([])) is None


def test_buffer_flat_keep_cap_save(tmp_path):
    b = Buffer(flat=("feats", "target"))
    for g, cnts in ((0, [2, 3]), (1, [1, 4])):
        cnt = np.array(cnts)
        f = np.concatenate([np.full((c, 2), 10 * g + i) for i, c in enumerate(cnts)])
        b.add({"gen": np.full(2, g), "cnt": cnt, "off": np.concatenate([[0], np.cumsum(cnt)[:-1]])},
              {"feats": f, "target": f[:, 0]})
    assert len(b) == 4 and list(b.cols["off"]) == [0, 2, 5, 6]
    b.save(tmp_path / "d.npz")
    b.cap(3)
    assert list(b.cols["cnt"]) == [3, 1, 4] and list(b.cols["off"]) == [0, 3, 4]
    assert list(b.cols["flat_target"]) == [1, 1, 1, 10, 11, 11, 11, 11]
    c = Buffer(flat=("feats", "target"))
    c.load(tmp_path / "d.npz", before_gen=1)                     # drop generation >= 1
    assert len(c) == 2 and len(c.cols["flat_feats"]) == 5


def test_play_logged_and_teacher_alignment():
    net = NumpyJev(JevTetrisModel(seed=0))
    rng = np.random.default_rng(0)
    ep = play_logged(net, 5, garbage=True, rng=rng)
    assert ep.topped_out and len(ep.chosen) == len(ep.feats) == len(ep.rows) > 0
    for kind in ("search2", "deep"):
        t = make_teacher(kind)
        sc = t(ep.rows[0], "IJLOSTZ"[ep.current[0]], "IJLOSTZ"[ep.preview[0]], ep.bag[0])
        assert len(sc) == len(ep.feats[0])
    t = make_teacher("expert", net)
    assert len(t(ep.rows[0], "IJLOSTZ"[ep.current[0]], "IJLOSTZ"[ep.preview[0]], ep.bag[0])) == len(ep.feats[0])
    with pytest.raises(ValueError):
        make_teacher("oracle")


def _tiny_cfg(**kw):
    return TetrisRSLConfig.quick(**(dict(episodes=4, steps=30, gate_pairs=4, bench_n=3, clean_n=1,
                                         clean_max_pieces=40, rt_levels=(0, 19), rt_max_pieces=30,
                                         heldout_episodes=2, heldout_decisions=40, play_max_pieces=60,
                                         min_relabel=50) | kw))


def test_tiny_rsl_generation_and_resume(tmp_path):
    store = RunStore(tmp_path, "tetris", "t")
    plugin = TetrisRSLPlugin(_tiny_cfg(), log=lambda s: None, cache_dir=store.dir)
    hist = run_rsl(plugin, 1, store, seed=0, always_promote_first=True, gate_pairs=4, log=lambda s: None)
    assert [e["gen"] for e in hist] == [0, 1]
    m = hist[1]["metrics"]
    assert m["train"]["relabelled"] > 0 and m["train"]["steps"] == 30
    g = m["gate"]
    assert g["n"] == 4 and isinstance(g["promote"], bool) and np.isfinite(g["mean"])
    assert m["promoted"] == (g["promote"] or g["forced_first"])
    b = m["bench"]
    for k in ("bench_mean", "bench_median", "clean_mean", "rt_l0", "rt_l19", "lat_median_ms", "agree",
              "choice_ece", "danger_brier"):
        assert k in b
    assert (store.dir / "dagger.npz").exists() and (store.dir / "outcome.npz").exists()
    n1 = len(plugin.dagger)
    p2 = TetrisRSLPlugin(_tiny_cfg(), log=lambda s: None, cache_dir=store.dir)
    p2._sync(store, 2)
    assert len(p2.dagger) == n1
    p2._loaded_from = None
    p2._sync(store, 1)                                   # retrying gen 1 drops its rows
    assert len(p2.dagger) == 0
    model = plugin.load_payload(store.load_generation(1))
    assert isinstance(model, JevTetrisModel)
    assert len(plugin.paired_eval(model, model, 1, seeds=[0, 1])) == 2


def test_cli_quick_smoke(tmp_path):
    from jev_arena.rsl.tetris_rsl import main
    hist = main(["--run-id", "cli", "--root", str(tmp_path), "--generations", "1", "--episodes", "2",
                 "--steps", "10", "--gate-pairs", "2", "--quick"])
    assert len(hist) == 2


def test_relabel_cap_and_soft_targets():
    plugin = TetrisRSLPlugin(_tiny_cfg(max_relabel=7, min_relabel=50), log=lambda s: None)
    net = NumpyJev(JevTetrisModel(seed=0))
    eps = [play_logged(net, s, garbage=False, rng=np.random.default_rng(s), max_pieces=30) for s in range(2)]
    st = plugin.relabel(eps, make_teacher("search2"), 1, np.random.default_rng(0))
    assert st["relabelled"] == 7 == len(plugin.dagger)
    assert plugin.cfg.teacher_temperature == TetrisRSLConfig().teacher_temperature > 1

    def row_max(pl):
        d = pl.dagger.cols
        return np.maximum.reduceat(d["flat_target"], d["off"])
    hard = TetrisRSLPlugin(_tiny_cfg(max_relabel=7, min_relabel=50, teacher_temperature=1.0), log=lambda s: None)
    hard.relabel(eps, make_teacher("search2"), 1, np.random.default_rng(0))
    assert np.median(row_max(plugin)) < np.median(row_max(hard)) and (row_max(plugin) <= row_max(hard) + 1e-6).all()


def test_train_fits_teacher():
    cfg = _tiny_cfg(steps=200, min_relabel=400)
    plugin = TetrisRSLPlugin(cfg, log=lambda s: None)
    net = NumpyJev(JevTetrisModel(seed=0))
    eps = [play_logged(net, s, garbage=False, rng=np.random.default_rng(s), max_pieces=60) for s in range(4)]
    plugin.relabel(eps, make_teacher("search2"), 1, np.random.default_rng(0))
    m0 = JevTetrisModel(seed=0)
    cfg.steps = 1
    before = plugin.train(m0, 0)
    cfg.steps = 200
    after = plugin.train(JevTetrisModel(seed=0), 0)
    assert after["acc_vs_teacher"] > before["acc_vs_teacher"] + 0.1
    assert after["loss_policy"] < before["loss_policy"]


def test_cli_first_margin_forces_first_promotion(tmp_path, monkeypatch):
    import jev_arena.rsl.tetris_rsl as tr
    seen = {}
    monkeypatch.setattr(tr, "run_rsl", lambda *a, **kw: seen.update(kw) or [])
    tr.main(["--run-id", "x", "--root", str(tmp_path), "--quick"])
    assert seen["first_margin"] == 2.0 and seen["always_promote_first"] and seen["max_rounds"] == 2
