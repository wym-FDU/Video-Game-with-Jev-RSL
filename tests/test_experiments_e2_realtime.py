"""E2 helpers: exact decision cache, fixed-latency skip, episode stats, router stats."""
import pytest

from jev_arena.experiments import common as C
from jev_arena.experiments import e2_realtime as E2
from jev_arena.games.tetris import TetrisSession, tetris_questions

TRACES = {"search2": [3.0, 40.0, 900.0], "el-tetris": [0.3], "jev": [0.3, 0.5], "random": [0.0]}


def _strip(ep):
    return {k: v for k, v in ep.items() if k != "wall_s"}


def test_trace_seed_stable():
    assert E2.trace_seed("deep", 7, 0) == E2.trace_seed("deep", 7, 0)
    assert E2.trace_seed("deep", 7, 0) != E2.trace_seed("deep", 8, 0)


def test_cache_key_and_hits():
    eng = E2.DecisionCache(C.make_engine("tetris", "search2"))
    s = TetrisSession(C.eval_seeds("tetris", 1)[0], level=9)
    st = s.observation()
    st["_session"] = s
    qs = tetris_questions(st, ("action",))
    r1, r2 = eng.decide(st, qs), eng.decide(st, qs)
    assert (eng.hits, eng.misses) == (1, 1)
    assert r1.answers["action"].choice == r2.answers["action"].choice and r2.meta["cache_hit"]


@pytest.mark.parametrize("level", [19])
def test_cache_does_not_change_episode(level):
    seed = C.eval_seeds("tetris", 1)[0]
    eps = []
    for cache in (True, False):
        bank = E2.EngineBank(TRACES, cache=cache)
        eps.append(_strip(E2.run_episode(bank.build("search2", 11), seed, level, max_pieces=15)))
    assert eps[0] == eps[1]
    # and a second pass through the warm cache is identical too
    bank = E2.EngineBank(TRACES)
    a = _strip(E2.run_episode(bank.build("search2", 11), seed, level, max_pieces=15))
    b = _strip(E2.run_episode(bank.build("search2", 11), seed, level, max_pieces=15))
    assert a == b == eps[0]
    assert bank.cache_stats()["search2"]["hits"] == b["pieces"] - b["skipped_calls"]   # 2nd pass: all hits


def test_fixed_latency_over_lock_never_calls_engine():
    bank = E2.EngineBank(TRACES)
    eng = bank.fixed("search2", 5000.0)
    ep = E2.run_episode(eng, C.eval_seeds("tetris", 1)[0], 29, max_pieces=15)
    assert ep["reasons"] == {"locked_before_answer": ep["pieces"]}
    assert ep["skipped_calls"] == ep["pieces"] == eng.n_skipped
    assert bank.cache_stats()["search2"]["misses"] == 0


def test_aggregate_and_garbage_variant():
    bank = E2.EngineBank(TRACES)
    eps = E2.run_cell(bank, "el-tetris", 5, C.eval_seeds("tetris", 2), 20, variant="garbage")
    row = E2.aggregate(eps)
    assert row["n"] == 2 and abs(sum(row["reasons"].values()) - 1) < 1e-9
    assert row["lines_lo"] <= row["lines_mean"] <= row["lines_hi"]


def test_router_episode_stats():
    bank = E2.EngineBank(TRACES)
    eng = bank.build("router:search2:1.01", 3)
    ep = E2.run_episode(eng, C.eval_seeds("tetris", 1)[0], 0, max_pieces=12)
    assert ep["escalation_rate"] == 1.0 and sum(ep["conf_hist"]) == ep["pieces"]
    assert bank.info("router:search2:1.01")["s1"]["gen"] is not None
    assert E2.resolve_tau("0.4") == (0.4, {"source": "cli"})


def test_t_ci_and_paired_diff():
    m, lo, hi = E2.t_ci([5.0])
    assert m == 5.0 and lo is None and hi is None
    m, lo, hi = E2.t_ci([1.0, 2.0, 3.0])                     # sd 1, n 3 -> t_{.975,2} = 4.303
    assert abs((hi - m) - 4.303 / 3 ** 0.5) < 1e-9
    d = E2.paired_diff({"a": 3, "b": 4, "c": 5}, {"a": 1, "b": 2, "c": 3})
    assert d["n"] == 3 and d["mean"] == 2 and not d["significant"]      # constant +2, n=3: sign test p=.25
    six = {str(i): 2.0 for i in range(6)}
    assert E2.paired_diff(six, {k: 0.0 for k in six})["significant"]   # n=6: p=.031
    assert not E2.paired_diff({"a": 1, "b": 5}, {"a": 2, "b": 2})["significant"]
    assert not E2.paired_diff({"a": 9}, {"a": 1})["significant"]       # n = 1


class _Echo:
    name = "echo"

    def decide(self, state, questions):
        from jev_arena.jev import DecisionResult
        return DecisionResult({}, "echo", 0.0, {})


def test_crn_latency_depends_on_piece_not_history():
    tr = [float(i) for i in range(100)]
    a, b = E2.CRNLatency(_Echo(), tr, "deep|7|0"), E2.CRNLatency(_Echo(), tr, "deep|7|0")
    for p in range(5):                                       # a has seen 5 extra calls
        a.decide({"pieces": p}, {})
    la = [a.decide({"pieces": p}, {}).meta["sim_latency_ms"] for p in (5, 9, 3)]
    lb = [b.decide({"pieces": p}, {}).meta["sim_latency_ms"] for p in (5, 9, 3)]
    assert la == lb
    other = E2.CRNLatency(_Echo(), tr, "deep|8|0")
    assert [other.decide({"pieces": p}, {}).meta["sim_latency_ms"] for p in range(20)] != \
        [b.decide({"pieces": p}, {}).meta["sim_latency_ms"] for p in range(20)]


def test_router_streams_do_not_depend_on_tau():
    bank = E2.EngineBank(TRACES)
    r1, r2 = bank.build("router:search2:0", 5), bank.build("router:search2:1.01", 5)
    assert r1.system1.key == r2.system1.key == "jev|5|0" and r1.system2.key == r2.system2.key


def test_jev_pin_and_sha_check():
    g = E2.pin_jev()
    bank = E2.EngineBank(TRACES, jev_gen=g)
    info = C.engine_info(bank.base("jev"))
    assert info["gen"] == g and bank.jev_pin()["gen"] == g
    with pytest.raises(RuntimeError):
        E2.EngineBank(TRACES, jev_gen=g, jev_sha="not-a-sha").base("jev")


def test_resolve_tau_checks(tmp_path, monkeypatch):
    import json
    paths = {False: tmp_path / "full.json", True: tmp_path / "quick.json"}
    monkeypatch.setattr(C, "results_path", lambda name, quick=False: paths[quick])
    monkeypatch.setattr(C, "ROOT", tmp_path)
    opt = lambda s2, t: {s2: {"overall": {"tau": t, "significant": False, "indistinguishable": [t]}}}
    paths[True].write_text(json.dumps({"optimum": opt("deep-wide", 0.4), "engines": {"jev": {"sha256": "abc"}}}))
    assert E2.resolve_tau("auto", "deep-wide", "abc")[0] == 0.4
    with pytest.warns(UserWarning):
        tau, info = E2.resolve_tau("auto", "deep-wide", "zzz")                # other Jev
    assert tau == E2.DEFAULT_TAU and info["source"] == "default" and info["rejected"]
    paths[True].write_text(json.dumps({"optimum": opt("deep", 0.4), "engines": {"jev": {"sha256": "abc"}}}))
    with pytest.warns(UserWarning):
        assert E2.resolve_tau("auto", "deep-wide", "abc")[0] == E2.DEFAULT_TAU
    paths[False].write_text(json.dumps({"sweep": {}}))                   # full run in progress
    with pytest.raises(RuntimeError):
        E2.resolve_tau("auto", "deep-wide", "abc")
