"""E3: registry parsing, generation selection, re-eval cache, re-eval metrics, figures."""
import json

import matplotlib
matplotlib.use("Agg")

from jev_arena.engines.heuristic_backgammon import BackgammonHeuristic  # noqa: E402
from jev_arena.engines.random_engine import RandomEngine  # noqa: E402
from jev_arena.experiments import e3_curves as E  # noqa: E402
from jev_arena.viz import style  # noqa: E402


def _reg(game):
    gate = {"n": 10, "mean": 1.5, "sd": 1.0, "ci_low": 0.5, "ci_high": 2.5, "lcb": 0.6,
            "promote": True, "rounds": 2, "forced_first": False}
    if game == "tetris":
        bench = lambda v: {"bench_mean": v, "clean_frac": 0.9, "rt_l19_frac": 0.5, "agree": 0.6}
        train = {"relabelled": 1000, "dagger_size": 2000, "time_s": {"play": 1.0}}
    else:
        bench = lambda v: {"wr_random": 0.9, "wr_heur": v, "ppg_heur": -0.1, "games_trained": 100,
                           "random": {"games": 200}, "heur": {"games": 2000}, "brier": 0.2, "ece": 0.05}
        train = {"games": 100}
    gens = [{"gen": 0, "promoted": True, "model_sha256": "a" * 64,
             "metrics": {"gate": None, "bench": bench(0.1), "train": {}, "time_s": {"bench": 60.0}}},
            {"gen": 1, "promoted": True, "model_sha256": "b" * 64,
             "metrics": {"gate": gate, "bench": bench(0.4), "train": train,
                         "time_s": {"improve": 30.0, "eval": 10.0, "bench": 20.0}}},
            {"gen": 2, "promoted": False, "model_sha256": "c" * 64,
             "metrics": {"gate": dict(gate, mean=-0.1, promote=False), "bench": bench(0.3),
                         "train": train, "time_s": {"improve": 1.0}}}]
    return {"game": game, "run_id": "r", "champion": 1, "generations": gens}


def test_rows_and_wilson():
    t = E.tetris_rows(_reg("tetris"))
    assert [r["gen"] for r in t] == [0, 1, 2] and t[1]["is_champion"] and not t[2]["promoted"]
    assert t[1]["wall_s"] == 60.0 and t[1]["relabelled"] == 1000 and t[0]["gate"] is None
    assert t[1]["gate"]["rounds"] == 2 and t[1]["bench_ci"] is None
    b = E.bg_rows(_reg("backgammon"))
    lo, hi = b[1]["wr_heur_ci"]
    assert lo < 0.4 < hi and hi - lo < 0.05 and b[1]["games_heur"] == 2000


def test_select_gens():
    assert E.select_gens([0, 1, 2], 1, None) == [0, 1, 2]
    s = E.select_gens(list(range(20)), 7, 4)
    assert len(s) == 4 and {0, 7, 19} <= set(s)
    assert E.select_gens(list(range(10)), 9, 2) == [0, 9]


def test_cache_incremental(tmp_path):
    calls = []
    cfg = {"bench_n": 1}
    p = E.cache_path("tetris", "r", 3, "f" * 64, cfg, root=tmp_path)
    assert p != E.cache_path("tetris", "r", 3, "f" * 64, {"bench_n": 2}, root=tmp_path)
    assert p != E.cache_path("tetris", "r", 3, "e" * 64, cfg, root=tmp_path)
    f = lambda: calls.append(1) or {"x": 1.5}
    assert E.cached(p, f) == ({"x": 1.5}, False)
    assert E.cached(p, f) == ({"x": 1.5}, True) and len(calls) == 1


def test_reeval_small():
    cfg = {"bench_n": 2, "clean_n": 1, "clean_pieces": 20, "bg_pairs": 1}
    r = E.reeval_tetris(RandomEngine(seed=0), cfg)          # tops out fast: keeps the test short
    assert len(r["bench_lines"]) == 2 and r["bench_ci"] is None and r["clean_ci"] is None   # n < 3
    assert r["bench_seeds"] == E.C.eval_seeds("tetris", 2)
    assert 0 <= r["clean_frac"] <= 1.0
    h = BackgammonHeuristic()
    b = E.reeval_backgammon(h, h, cfg)
    assert b["games"] == 2 and len(b["points"]) == 2 and 0 <= b["wr_ci"][0] <= b["win_rate"] <= b["wr_ci"][1]


def test_collect_and_plots(tmp_path, monkeypatch):
    for game in ("tetris", "backgammon"):
        d = tmp_path / "runs" / game / "r"
        d.mkdir(parents=True)
        (d / "registry.json").write_text(json.dumps(_reg(game)))
    runs = E.collect(["tetris/r", "backgammon/r", "tetris/missing"], True, False, None,
                     root=tmp_path / "runs", log=lambda *_: None)
    assert set(runs) == {"tetris/r", "backgammon/r"}
    runs["tetris/r"]["reeval"] = [{"gen": 1, "bench_mean": 30.0, "bench_ci": [20.0, 40.0], "clean_frac": 0.9,
                                  "clean_mean": 180.0}]
    (tmp_path / "fig" / "quick").mkdir(parents=True)
    orig = style.savefig

    def fast_save(fig, name, **kw):                       # png only, low dpi, into tmp
        monkeypatch.setattr(style, "FIGURES", tmp_path / "fig")
        return orig(fig, name, formats=("png",), dpi=40)
    monkeypatch.setattr(style, "savefig", fast_save)
    for fn in (E.plot_tetris, E.plot_backgammon, E.plot_gate):
        assert all(p.exists() for p in fn(runs, True))
    assert any("1 P" in l for l in E.summary_lines(runs))


def test_t_ci():
    import numpy as np
    assert E.t975(7) == 2.365 and abs(E.t975(60) - 2.000) < 2e-3 and abs(E.t975(10_000) - 1.960) < 1e-3
    x = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    lo, hi = E.t_ci(x)
    h = 2.365 * np.std(x, ddof=1) / np.sqrt(8)
    assert abs(lo - (45 - h)) < 1e-9 and abs(hi - (45 + h)) < 1e-9
    assert E.t_ci([1.0, 2.0]) is None and E.t_ci([1.0, 2.0, 3.0]) is not None
    # cached rows written with the old normal CI are re-derived on load
    old = {"bench_lines": x, "bench_ci": [0, 1], "clean_lines": [1.0, 2.0], "clean_ci": [0, 1]}
    s = E.summarize("tetris", old)
    assert s["bench_ci"] == [lo, hi] and s["clean_ci"] is None
    b = E.summarize("backgammon", {"points": [1.0, -1.0, 2.0, -1.0, 1.0, 1.0]})
    assert b["ppg"] == 0.5 and b["pair_ci"] is not None and b["ppg_ci"] is not None
