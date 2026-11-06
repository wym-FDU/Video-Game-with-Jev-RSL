"""Tests for the Backgammon RSL plugin (TD(lambda) self-play)."""
from __future__ import annotations

import random

import numpy as np
import pytest

from jev_arena.engines.jev_backgammon import JevBackgammon, JevBackgammonModel
from jev_arena.engines.random_engine import RandomEngine
from jev_arena.rsl.backgammon_rsl import (BackgammonRSLPlugin, BGRSLConfig, calibration, main,
                                          match_stats, paired_points, self_play_game,
                                          train_selfplay)
from jev_arena.rsl.loop import run_rsl
from jev_arena.rsl.store import RunStore

TINY = dict(hidden=16, games_per_gen=10, gate_pairs=3, bench_random=4, bench_heuristic=4,
            log_every=5)


def test_self_play_deterministic_and_trains():
    m1, m2 = JevBackgammonModel(hidden=16), JevBackgammonModel(hidden=16)
    r1 = self_play_game(m1, random.Random(3), 0.01, 0.7, 0.01)
    r2 = self_play_game(m2, random.Random(3), 0.01, 0.7, 0.01)
    assert r1 == r2 and r1["winner"] in (0, 1) and r1["points"] in (1, 2, 3)
    assert np.array_equal(m1.W1, m2.W1) and m1.games_trained == 1
    assert not np.array_equal(m1.W1, JevBackgammonModel(hidden=16).W1)
    m3 = JevBackgammonModel(hidden=16)
    self_play_game(m3, random.Random(3), 0.01, 0.7, train=False)
    assert np.array_equal(m3.W1, JevBackgammonModel(hidden=16).W1)


def test_train_selfplay_league_and_stats():
    m = JevBackgammonModel(hidden=16)
    blocks = []
    s = train_selfplay(m, 10, 0, 0.01, 0.7, league=[JevBackgammonModel(hidden=16, seed=9)],
                       league_frac=0.5, log_every=5, on_block=blocks.append)
    assert s["games"] == 10 and 0 < s["league_games"] < 10 and len(blocks) == 2
    assert s["games_per_s"] > 0 and m.games_trained == 10


def test_calibration_metrics():
    c = calibration([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0])
    assert c["brier"] == pytest.approx(0.01) and c["ece"] == pytest.approx(0.1)
    assert calibration([], [])["brier"] is None


def test_paired_points_identical_models_zero():
    m = JevBackgammonModel(hidden=16)
    assert paired_points(JevBackgammon(m), JevBackgammon(m.copy()), [1, 2, 3]) == [0.0] * 3


def test_match_stats_fields():
    r = match_stats(JevBackgammon(JevBackgammonModel(hidden=16)), RandomEngine(0), 4)
    assert r["games"] == 4 and 0 <= r["wr_ci"][0] <= r["win_rate"] <= r["wr_ci"][1] <= 1
    assert r["calibration"]["n"] > 0 and r["lat_ms_median"] > 0


def test_run_rsl_tiny_and_resume(tmp_path):
    plugin = BackgammonRSLPlugin(BGRSLConfig(**TINY), log=lambda s: None)
    store = RunStore(tmp_path, "backgammon", "t")
    hist = run_rsl(plugin, 2, store, gate_pairs=3, log=lambda s: None, n_boot=200)
    assert [e["gen"] for e in hist] == [0, 1, 2]
    b = hist[1]["metrics"]["bench"]
    assert {"wr_random", "wr_heur", "brier", "ece", "lat_ms"} <= set(b)
    assert hist[1]["metrics"]["train"]["games"] == 10
    assert len(store.read_jsonl("bg_selfplay")) == 4
    m = plugin.load_payload(store.load_generation(2))
    # gen 2 continues from the gen-1 champion if it was promoted, else from gen 0
    assert isinstance(m, JevBackgammonModel) and m.games_trained == (20 if hist[1]["promoted"] else 10)
    assert plugin.alpha_for(1) == pytest.approx(plugin.cfg.alpha)
    plugin2 = BackgammonRSLPlugin(BGRSLConfig(**TINY), log=lambda s: None)
    hist2 = run_rsl(plugin2, 3, RunStore(tmp_path, "backgammon", "t"), gate_pairs=3,
                    log=lambda s: None, n_boot=200)
    assert [e["gen"] for e in hist2] == [0, 1, 2, 3]


def test_cli_tiny(tmp_path):
    hist = main(["--run-id", "cli", "--root", str(tmp_path), "--generations", "1",
                 "--games-per-gen", "5", "--gate-pairs", "2", "--hidden", "16",
                 "--bench-random", "2", "--bench-heuristic", "2"])
    assert len(hist) == 2 and (tmp_path / "backgammon" / "cli" / "registry.json").exists()


class _AlwaysPromote(BackgammonRSLPlugin):
    def paired_eval(self, candidate, champion, gen, seeds=None):
        return [1.0, 1.1, 0.9]


LEAGUE = dict(TINY, games_per_gen=12, bench_random=0, bench_heuristic=0, log_every=0,
              league_frac=0.5, league_size=5)


def _run(tmp_path, run_id, gens):
    plugin = _AlwaysPromote(BGRSLConfig(**LEAGUE), log=lambda s: None)
    return run_rsl(plugin, gens, RunStore(tmp_path, "backgammon", run_id), gate_pairs=2,
                   log=lambda s: None, n_boot=100)


def test_resume_reproduces_uninterrupted_run(tmp_path):
    full = _run(tmp_path, "full", 3)
    _run(tmp_path, "res", 2)
    resumed = _run(tmp_path, "res", 3)
    for a, b in zip(full[1:], resumed[1:]):
        ta, tb = a["metrics"]["train"], b["metrics"]["train"]
        assert (ta["league_gens"], ta["league_games"]) == (tb["league_gens"], tb["league_games"])
    assert full[3]["metrics"]["train"]["league_gens"] == [0, 1]
    sa, sb = RunStore(tmp_path, "backgammon", "full"), RunStore(tmp_path, "backgammon", "res")
    for k in ("W1", "b1", "W2", "b2"):
        assert np.array_equal(sa.load_generation(3)[k], sb.load_generation(3)[k])


def test_forced_first_promotion_with_margin(tmp_path):
    class Weak(BackgammonRSLPlugin):    # mean > 0 but not significant
        def paired_eval(self, candidate, champion, gen, seeds=None):
            return [3.0, -2.0, 1.0, -1.0, 0.5]
    hist = run_rsl(Weak(BGRSLConfig(**LEAGUE), log=lambda s: None), 1,
                   RunStore(tmp_path, "backgammon", "f"), gate_pairs=5, log=lambda s: None,
                   n_boot=200, always_promote_first=True, first_margin=5.0)
    g = hist[1]["metrics"]["gate"]
    assert not g["promote"] and g["forced_first"] and hist[1]["promoted"]


def test_benchmark_opponent_fixed_across_gens():
    plugin = BackgammonRSLPlugin(BGRSLConfig(**dict(TINY, bench_heuristic=0)), log=lambda s: None)
    m = JevBackgammonModel(hidden=16)
    assert plugin.benchmark(m, 1)["random"]["ppg"] == plugin.benchmark(m, 7)["random"]["ppg"]


def test_cli_passes_first_margin_and_final_check(tmp_path):
    main(["--run-id", "fm", "--root", str(tmp_path), "--generations", "1", "--games-per-gen", "5",
          "--gate-pairs", "2", "--max-rounds", "1", "--hidden", "16", "--bench-random", "0",
          "--bench-heuristic", "0", "--final-check", "2"])
    store = RunStore(tmp_path, "backgammon", "fm")
    assert store.read_json("rsl_config")["first_margin"] == 0.5
    assert store.read_json("final_check")["n_gates"] == 1


@pytest.mark.slow
def test_learns_to_beat_random():
    m = JevBackgammonModel()
    train_selfplay(m, 5000, 0, 0.01, 0.7)
    r = match_stats(JevBackgammon(m), RandomEngine(0), 100)
    assert r["win_rate"] > 0.8
