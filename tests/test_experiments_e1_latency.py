"""E1: state sampling, measurement records, trace building / session selection, job order."""
import pytest

from jev_arena.engines.heuristic_backgammon import BackgammonHeuristic
from jev_arena.engines.heuristic_tetris import TetrisElTetris
from jev_arena.experiments import common as C
from jev_arena.experiments import e1_latency as E


@pytest.fixture(scope="module")
def states():
    return {"tetris": E.sample_states("tetris", 6), "backgammon": E.sample_states("backgammon", 6)}


def test_sampling_reproducible_and_harness_like(states):
    t = states["tetris"]
    assert [s.obs["pieces"] for s in t] == [s.obs["pieces"] for s in E.sample_states("tetris", 6)]
    st, qs = t[0].request()
    assert set(qs) == {"action", "danger", "health"} and st["_session"].pieces == st["pieces"]
    assert set(qs["action"].options) == {o["id"] for o in st["options"]}
    b = states["backgammon"]
    st, qs = b[0].request(clock=250.0, heads=False)
    assert st["move_time_ms"] == 250.0 and set(qs) == {"action"} and len(qs["action"].options) > 1
    assert b[0].obs["move_time_ms"] is None                    # request does not mutate the sample
    assert all(s.optgen_ms >= 0 for s in t + b)


def test_garbage_states_after_per_episode_cap():
    sts = E.sample_states("tetris", 20)
    assert {s.kind for s in sts} == {"clean", "garbage"}


def test_measure_engine_record(states):
    r = E.measure_engine(TetrisElTetris(), states["tetris"], [0, 2, 4])
    assert r["n"] == 3 and sorted(r["state_idx"]) == [0, 2, 4] and r["invalid_choices"] == 0
    assert len(r["wall_ms"]) == len(r["cpu_ms"]) == 3 and len(r["loadavg_before"]) == 3
    assert r["wall"]["median"] > 0
    r = E.measure_engine(BackgammonHeuristic(), states["backgammon"], [1, 3], clock=1000.0)
    assert r["clock_ms"] == 1000.0 and r["n"] == 2


def _sess(load, wall, cpu, opt=(1.0, 2.0)):
    rec = {"engine": "deep", "n": 2, "wall_ms": wall, "cpu_ms": cpu, "state_idx": [1, 0], "load_mean": load,
           "clock_ms": None, "info": {}, "wall": C.lat_summary(wall), "cpu": C.lat_summary(cpu)}
    llm = {**rec, "engine": "llm-7b"}
    return {"states": {"tetris": {"optgen_ms": list(opt), "optgen_cpu_ms": [0.5, 0.25]}},
            "engines": {"tetris:deep": rec, "tetris:llm-7b": llm, "tetris:x": {"error": "boom"}}}


def test_build_traces_metric_session_and_cold():
    s0, s1 = _sess(90.0, [100.0, 200.0], [10.0, 20.0]), _sess(20.0, [30.0, 40.0], [11.0, 21.0])
    tr = E.build_traces([s0, s1])                                  # auto + min-load
    assert tr["traces"]["tetris"]["deep"] == [11.0, 21.0]          # CPU of the less loaded session
    assert tr["traces"]["tetris"]["llm-7b"] == [30.0, 40.0]        # LLM: wall
    assert tr["samples"]["tetris:deep"] == tr["traces"]["tetris"]["deep"]
    assert "tetris:x" not in tr["samples"] and tr["sources"]["tetris:deep"]["session"] == 1
    assert tr["traces_cold"]["tetris"]["deep"] == [11.0 + 0.25, 21.0 + 0.5]    # state_idx = [1, 0]
    assert E.build_traces([s0, s1], "wall", "first")["traces"]["tetris"]["deep"] == [100.0, 200.0]
    assert E.build_traces([s0, s1], "cpu", "latest", cold=True)["traces"]["tetris"]["deep"] == [11.25, 21.5]
    assert E.metric_for("search2", "auto", 250.0) == "cpu"                # default: CPU-clock budget


def test_trace_file_loads_with_common(tmp_path):
    import json
    tr = E.build_traces([_sess(5.0, [1.0, 2.0], [1.0, 2.0])])
    p = tmp_path / "t.json"
    p.write_text(json.dumps(tr))
    traces, src = C.load_traces(p)
    assert traces["tetris"]["deep"] == [1.0, 2.0] and src == str(p)


def test_jobs_order_and_keys():
    j = E.jobs(["tetris", "backgammon"], None, [1000.0])
    names = [n for _, n, _ in j]
    assert names[-4:] == ["llm-1.5b", "llm-1.5b", "llm-7b", "llm-7b"]
    assert ("backgammon", "search2", 1000.0) in j and ("tetris", "search2", 1000.0) not in j
    assert E.trace_key("search2", 1000.0) == "search2@1000" and E.subset(10, 3) == [0, 4, 9]


def test_eval_order_and_metrics():
    o = E.eval_order(range(20), 3)
    assert sorted(o) == list(range(20)) and o == E.eval_order(range(20), 3) and o != list(range(20))
    assert E.metric_for("search2", "auto", 250.0, "cpu") == "cpu"          # CPU-clock budget -> CPU time
    assert E.metric_for("search2", "auto", 250.0, None) == "wall"          # legacy wall-budget records
    assert E.metric_for("llm-7b", "auto") == "wall" and E.metric_for("deep", "auto") == "cpu"
    tr = E.build_traces([_sess(5.0, [1.0, 2.0], [3.0, 4.0])])
    assert tr["metrics"]["tetris"] == {"deep": "cpu", "llm-7b": "wall"}


def test_clocked_measure_uses_cpu_budget(states):
    from jev_arena.engines import search_backgammon as sb
    from jev_arena.experiments.e6_blitz import _CpuTime
    seen = []

    class Probe:
        name = "probe"

        def decide(self, s, q):
            seen.append(sb.time is _CpuTime)
            return BackgammonHeuristic().decide(s, q)
    r = E.measure_engine(Probe(), states["backgammon"], [0, 1], clock=250.0, n_warmup=0)
    assert all(seen) and r["budget_clock"] == "cpu"
    seen.clear()
    E.measure_engine(Probe(), states["backgammon"], [0, 1], n_warmup=0)
    assert not any(seen) and sb.time is not _CpuTime


def test_subset_run_merges_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    full = {"machine_start": C.machine_info(), "states": {}, "engines": {}}
    s_all = _sess(5.0, [1.0, 2.0], [1.0, 2.0])
    s_one = {"states": s_all["states"], "engines": {"tetris:deep": s_all["engines"]["tetris:deep"]}}
    it = iter([{**full, **s_all}, {**full, **s_one}])
    monkeypatch.setattr(E, "run_session", lambda *a, **k: next(it))
    E.main(["--quick", "--no-plot"])
    E.main(["--quick", "--no-plot", "--engines", "deep"])                  # subset: implicit --repeat
    d = C.load_results(C.TRACES_NAME, True)
    assert set(d["traces"]["tetris"]) == {"deep", "llm-7b"} and d["config"]["n_sessions"] == 2
