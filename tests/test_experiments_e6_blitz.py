"""Fast tests for E6 (backgammon blitz): Wilson CI, CPU-clock anytime wrapper,
skip-optimisation equivalence, forfeit accounting, figure."""
from __future__ import annotations

import time

import pytest

from jev_arena.engines import search_backgammon as sb
from jev_arena.engines.heuristic_backgammon import BackgammonHeuristic
from jev_arena.engines.search_backgammon import BackgammonSearch
from jev_arena.experiments import e6_blitz as E
from jev_arena.games.backgammon import BackgammonSession, make_questions

SEED = 7_500_000


def _bank(traces, skip=True, names=("heuristic", "random")):
    over = {"heuristic": BackgammonHeuristic(name="heuristic")}
    return E.EngineBank(list(names), live=False, traces=traces, skip=skip, overrides=over)


def test_wilson():
    lo, hi = E.wilson(20, 40)
    assert lo == pytest.approx(0.3520, abs=1e-3) and hi == pytest.approx(0.6480, abs=1e-3)
    assert E.wilson(0, 10)[0] == 0.0 and E.wilson(10, 10)[1] == 1.0


def test_kind():
    assert E.kind(("jev", "heuristic")) == "fast"
    assert E.kind(("search2", "heuristic")) == "search"
    assert E.kind(("llm-7b", "jev")) == "llm"


def test_cpu_clock_anytime_restores_and_charges_cpu():
    eng = E.CpuClockAnytime(BackgammonSearch(name="search2"))
    s = BackgammonSession(SEED, move_time_ms=100.0)
    res = eng.decide(s.observation(), make_questions(s.legal_options()))
    assert sb.time is time                                # module clock restored
    assert res.meta["sim_latency_ms"] > 0 and not res.meta["skipped_call"]
    assert res.meta["budget_ms"] == 50.0
    assert res.choice("action") in {o.id for o in s.legal_options()}


def test_skip_does_not_change_results_and_forfeits_counted():
    traces = {"heuristic": [40.0, 300.0, 600.0], "random": [1.0]}
    cells = [E.run_cell(_bank(traces, skip), ("heuristic", "random"), 250.0, 4, SEED, 3, 400)
             for skip in (True, False)]
    a, b = cells
    assert a["games"] == b["games"] and a["latency0"] == b["latency0"]
    assert a["stats0"]["skipped_rate"] > 0 and b["stats0"]["skipped_rate"] == 0
    assert 0 < a["forfeit_rate0"] < 1 and a["forfeit_rate1"] == 0
    assert a["forfeit_rate0"] == pytest.approx(a["stats0"]["skipped_rate"])
    full = E.run_cell(_bank({"heuristic": [300.0], "random": [1.0]}), ("heuristic", "random"),
                      250.0, 2, SEED, 3, 400)
    assert full["forfeit_rate0"] == 1.0
    noclk = E.run_cell(_bank(traces), ("heuristic", "random"), None, 2, SEED, 3, 400)
    assert noclk["forfeit_rate0"] == 0.0 and noclk["stats0"]["skipped_rate"] == 0


def test_missing_trace_falls_back_to_live():
    with pytest.warns(UserWarning):
        bank = _bank({"random": [1.0]})
    assert bank.mode["heuristic"] == "live_fallback" and bank.mode["random"] == "trace"


def test_plot_and_table():
    cells = [{"pairing": "jev vs heuristic", "engine0": "jev", "engine1": "heuristic", "clock_ms": ck,
              "n_games": 10, "win_rate0": w, "win_ci": list(E.wilson(int(w * 10), 10)), "ppg0": 0.1,
              "forfeit_rate0": 0.0, "forfeit_rate1": 0.0, "mean_ms0": 1.0, "mean_ms1": 2.0}
             for ck, w in ((100.0, 0.6), (None, 0.7))]
    assert len(E.table(cells)) == 3
    fig = E.plot(cells)
    assert fig.axes[0].get_ylabel()


def test_ppg_ci_t_interval_and_small_n():
    m, lo, hi = E.ppg_ci([-2.0, -2.0])
    assert m == -2.0 and lo is None and hi is None          # n < 10: no (degenerate) CI
    xs = [1.0, -1.0] * 10
    m, lo, hi = E.ppg_ci(xs)
    sd = (sum((x - m) ** 2 for x in xs) / 19) ** 0.5
    assert m == 0.0 and hi == pytest.approx(2.093 * sd / 20 ** 0.5, abs=2e-3) and lo == -hi
    assert E.t_quantile(9) == pytest.approx(2.262, abs=1e-3)


def test_parse_pairing_and_clock():
    assert E.parse_pairing("jev:heuristic") == ("jev", "heuristic")
    assert E.parse_pairing("router:search2:0.5:jev") == ("router:search2:0.5", "jev")
    assert E.parse_pairing("jev/router:search2:0.5") == ("jev", "router:search2:0.5")
    assert E.parse_clock("none") is None and E.parse_clock("25") == 25.0
    for bad in ("0", "-5"):
        with pytest.raises(ValueError):
            E.parse_clock(bad)
    with pytest.raises(SystemExit):
        E.main(["--quick", "--games-fast", "3", "--pairings", "random:heuristic", "--no-plot"])


def _trace_file(path, n):
    import json
    path.write_text(json.dumps({"traces": {"backgammon": {"heuristic": [1.0] * n}},
                                "sources": {"backgammon:heuristic": {"metric": "wall", "load_mean": 99.0, "n": n}}}))
    return path


def test_full_run_refuses_quick_or_short_traces(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        E.load_checked_traces(str(_trace_file(tmp_path / "short.json", 10)), quick=False, allow_quick=False)
    with pytest.warns(UserWarning):
        E.load_checked_traces(str(tmp_path / "short.json"), quick=True, allow_quick=False)
    ok = _trace_file(tmp_path / "ok.json", E.MIN_TRACE_N)
    tr, src, _ = E.load_checked_traces(str(ok), quick=False, allow_quick=False)
    assert len(tr["heuristic"]) == E.MIN_TRACE_N and src["backgammon:heuristic"]["metric"] == "wall"
    # default path resolving to the quick file is refused in a full run
    monkeypatch.setattr(E.C, "traces_path", lambda quick=False: ok if quick else tmp_path / "missing.json")
    with pytest.raises(SystemExit):
        E.load_checked_traces(None, quick=False, allow_quick=False)


def test_trace_info_records_metric_and_scaled_forfeit():
    src = {"backgammon:heuristic": {"metric": "wall", "load_mean": 99.0}}
    bank = E.EngineBank(["heuristic"], live=False, traces={"heuristic": [50.0, 150.0, 400.0, 1000.0]},
                        overrides={"heuristic": BackgammonHeuristic(name="heuristic")}, trace_sources=src)
    d = bank.trace_info("heuristic", 100.0)
    assert d["n"] == 4 and d["metric"] == "wall" and d["load_mean"] == 99.0
    assert d["p_over_clock"] == 0.75 and d["p_over_clock_scaled"] == {"0.5": 0.5, "0.2": 0.25}
    assert bank.info("heuristic")["trace"]["metric"] == "wall"


def test_jev_sha_mismatch_raises():
    class Fake:
        name = "jev"

        def __init__(self, sha):
            self.provenance = {"sha256": sha}
    with pytest.raises(RuntimeError):
        E.EngineBank(["jev", "jev-2ply"], live=True, traces=None, overrides={"jev": Fake("a"), "jev-2ply": Fake("b")})


def test_answer_changed_rate_against_no_clock():
    over = {"search2": BackgammonSearch(name="search2")}
    bank = E.EngineBank(["search2", "random"], live=False, traces={"random": [0.01]}, overrides=over)
    ref = E.run_cell(bank, ("search2", "random"), None, 2, SEED, 0, 10)
    assert ref["stats0"]["answer_compared"] == 0 and bank.caches["search2"]
    tight = E.run_cell(bank, ("search2", "random"), 10.0, 2, SEED, 0, 10)
    s = tight["stats0"]
    assert s["answer_compared"] > 0 and 0.0 <= s["answer_changed_rate"] <= 1.0
    assert s["shadow_calls"] <= s["answer_compared"]
    again = E.run_cell(bank, ("search2", "random"), None, 2, SEED, 0, 10)
    assert again["games"] == ref["games"]                     # shadow calls do not perturb play
