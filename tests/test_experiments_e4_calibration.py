"""E4: rank statistics, calibration metrics, generation picks, episode recording."""
import numpy as np
import pytest

from jev_arena.engines.heuristic_backgammon import BackgammonHeuristic
from jev_arena.engines.heuristic_tetris import TetrisElTetris
from jev_arena.engines.jev_backgammon import JevBackgammon, JevBackgammonModel
from jev_arena.engines.jev_tetris import JevTetris, JevTetrisModel
from jev_arena.experiments import e4_calibration as E
from jev_arena.games.tetris import TetrisSession
from jev_arena.rsl.tetris_rsl import ece as rsl_ece


def test_rank_stats():
    assert E.rankdata([3, 1, 2, 2]).tolist() == [4.0, 1.0, 2.5, 2.5]
    assert E.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert E.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert E.spearman([1, 1, 1], [1, 2, 3]) is None
    assert E.auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert E.auc([0.5, 0.5], [1, 0]) == 0.5 and E.auc([0.3], [1]) is None


def test_calibration_metrics():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(float)
    c = E.calib(p, y)
    assert c["ece"] < 0.02 and c["ece"] == pytest.approx(rsl_ece(p, y))
    assert c["brier"] == pytest.approx(((p - y) ** 2).mean())
    assert sum(b["n"] for b in c["bins"]) == 20000
    assert all(b["ci"][0] - 1e-9 <= b["freq"] <= b["ci"][1] + 1e-9 for b in c["bins"])
    assert c["n_clusters"] == 20000 and c["auc_ci"][0] < c["auc"] < c["auc_ci"][1]
    assert c["brier_ci"][0] < c["brier"] < c["brier_ci"][1]
    bad = E.calib(np.full(100, 0.9), np.zeros(100))
    assert bad["ece"] == pytest.approx(0.9) and E.calib([], [])["n"] == 0


def test_pick_gens():
    reg = {"champion": 8, "generations": [{"gen": g, "promoted": g in (0, 2, 3, 6, 8)} for g in range(10)]}
    assert E.pick_gens(reg) == {"gen0": 0, "mid": 3, "final": 8}
    assert E.pick_gens({"champion": 0, "generations": [{"gen": 0, "promoted": True}]}) == {"gen0": 0}
    assert E.pick_gens(reg, [1, 9]) == {"gen1": 1, "gen9": 9}
    with pytest.raises(LookupError):
        E.pick_gens(reg, [42])


def test_cluster_bootstrap_widens_ci():
    """Labels shared within clusters: the cluster CI must be much wider than the naive one."""
    rng = np.random.default_rng(1)
    k, m = 8, 50                                   # 8 episodes x 50 decisions, one label each
    y = np.repeat((rng.random(k) < 0.5).astype(float), m)
    p = np.clip(np.repeat(rng.random(k), m) + rng.normal(0, 0.02, k * m), 0, 1)
    cid = np.repeat(np.arange(k), m)
    naive, clus = E.calib(p, y), E.calib(p, y, cid)
    assert clus["n"] == k * m and clus["n_clusters"] == k
    w = lambda c: c["brier_ci"][1] - c["brier_ci"][0]
    assert w(clus) > 3 * w(naive)
    assert sum(b["n"] for b in clus["bins"]) == k * m and all(b["n_clusters"] >= 1 for b in clus["bins"])
    ci = E.cluster_mean_ci(np.repeat(np.arange(k, dtype=float), m), cid)
    assert ci[0] < 3.5 < ci[1] and E.cluster_mean_ci([1.0, 2.0], [0, 0]) is None
    # weighted AUC with unit weights equals the plain AUC
    u, inv = np.unique(p, return_inverse=True)
    assert E._wauc(inv, len(u), y == 1, y == 0, np.ones_like(p)) == pytest.approx(E.auc(p, y))


def test_select_run(tmp_path, monkeypatch):
    import json
    regs = {"a": {"champion": 1, "generations": [{"gen": 0, "promoted": True}, {"gen": 1, "promoted": True}]},
            "b": {"champion": 3, "generations": [{"gen": g, "promoted": g != 1} for g in range(5)]}}
    for r, reg in regs.items():
        (tmp_path / "tetris" / r).mkdir(parents=True)
        (tmp_path / "tetris" / r / "registry.json").write_text(json.dumps(reg))
    monkeypatch.setitem(E.C.DEFAULT_RUNS, "tetris", ("a", "b"))
    run, reg, why = E.select_run("tetris", None, tmp_path)
    assert run == "b" and E.lineage_len(reg) == 3 and "longest" in why
    assert E.pick_gens(reg) == {"gen0": 0, "mid": 2, "final": 3}
    assert E.select_run("tetris", "a", tmp_path)[2] == "explicit"
    with pytest.raises(LookupError):
        E.select_run("tetris", "nope", tmp_path)


def test_tetris_episode_records():
    jev = JevTetris(JevTetrisModel(seed=0))
    r = E.tetris_episode(jev, TetrisElTetris(), TetrisSession(3, realtime=False, max_pieces=40),
                         np.random.default_rng(0), 1.0)
    n = r["pieces"]
    assert all(len(r[k]) == n for k in ("maxprob", "conf", "danger", "health", "agree", "danger_y", "health_y"))
    assert sum(a is not None for a in r["agree"]) >= n - 2     # no budget: every multi-option decision
    assert all(0 <= p <= 1 for p in r["maxprob"]) and all(0 <= h <= 4 for h in r["health"])
    if not r["topped_out"]:
        assert all(d == -1 for d in r["danger_y"][-30:])


def test_bg_eval_small():
    jev = JevBackgammon(JevBackgammonModel(seed=0))
    r = E.bg_eval(jev, BackgammonHeuristic(), {"bg_pairs": 1, "ref_frac": 1.0})
    assert r["games"] == 2 and r["choice"]["n_ref"] > 3 and r["win"]["n_clusters"] == 1
    assert r["win"]["n"] == r["decisions"] and set(np.unique([b["n"] > 0 for b in r["win"]["bins"]])) <= {True}
