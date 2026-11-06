"""Experiment infrastructure: seeds, trace latency + skip equivalence, results I/O, factory, viz."""
import json
import random

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from jev_arena.engines.heuristic_backgammon import BackgammonHeuristic  # noqa: E402
from jev_arena.engines.heuristic_tetris import TetrisElTetris  # noqa: E402
from jev_arena.experiments import common as C  # noqa: E402
from jev_arena.games import backgammon as bg  # noqa: E402
from jev_arena.games import tetris as tt  # noqa: E402
from jev_arena.rsl import loop  # noqa: E402
from jev_arena.rsl.tetris_rsl import HELDOUT_LABEL_BASE  # noqa: E402


class Counting:
    """Deterministic engine that counts real calls."""

    def __init__(self, inner):
        self.inner, self.name, self.calls = inner, inner.name, 0

    def decide(self, state, questions):
        self.calls += 1
        return self.inner.decide(state, questions)


def test_seed_ranges_disjoint():
    ev = set(C.eval_seeds("tetris", 1000)) | set(C.eval_seeds("backgammon", 1000))
    lat = set(C.latency_seeds("tetris", 1000)) | set(C.latency_seeds("backgammon", 1000))
    rsl = set(loop.heldout_seeds(10_000)) | set(range(HELDOUT_LABEL_BASE, HELDOUT_LABEL_BASE + 10_000))
    rsl |= {loop.gate_seeds(g, 1, 9_999)[0] for g in range(500)} | set(loop.gate_seeds(0, 10_000))
    assert not ev & lat and not ev & rsl and not lat & rsl
    assert max(ev | lat) < loop.TRAIN_LO
    assert C.eval_seeds("tetris", 3) == C.eval_seeds("tetris", 3)


def test_tetris_skip_does_not_change_trajectory():
    trace = [5.0, 40.0, 3000.0]                       # 3000 ms always beyond lock at level 10
    runs = []
    for skip in (False, True):
        inner = Counting(TetrisElTetris())
        eng = C.TraceLatency(inner, trace, seed=3, skip_if_over=C.tetris_lock_bound if skip else None)
        r = tt.play_episode(eng, seed=11, level=10, max_pieces=80, questions=("action",))
        runs.append((r, inner.calls, eng.n_skipped))
    (a, ca, sa), (b, cb, sb) = runs
    assert (a["lines"], a["pieces"], a["latencies"], a["reasons"]) == \
        (b["lines"], b["pieces"], b["latencies"], b["reasons"])
    assert sa == 0 and sb > 0 and cb == ca - sb
    assert a["reasons"]["locked_before_answer"] >= sb


def test_tetris_lock_bound_matches_session():
    s = tt.TetrisSession(5, level=8)
    obs = s.observation()
    bound = C.tetris_lock_bound(obs)
    opt = s.legal_options()[-1].id
    s2 = tt.TetrisSession(5, level=8)
    assert s.step(opt, bound + 1e-3).info["reason"] == "locked_before_answer"
    assert s2.step(opt, bound - 1.0).info["reason"] != "locked_before_answer"
    assert C.tetris_lock_bound(tt.TetrisSession(5, realtime=False).observation()) is None


def test_backgammon_skip_does_not_change_game():
    out = []
    for skip in (False, True):
        inner = Counting(BackgammonHeuristic(name="heuristic"))
        eng = C.TraceLatency(inner, [10.0, 400.0], seed=1, skip_if_over=C.bg_clock_bound if skip else None)
        r = bg.play_game([eng, BackgammonHeuristic()], seed=21, move_time_ms=100.0, max_turns=120)
        out.append((r, inner.calls, eng.n_skipped))
    (a, ca, _), (b, cb, sb) = out
    assert (a["score"], a["turns"], a["reasons"], a["latencies"][0]) == (b["score"], b["turns"], b["reasons"],
                                                                          b["latencies"][0])
    assert sb > 0 and cb == ca - sb and a["reasons"]["deadline_missed"] >= sb


def test_trace_sampling_seeded_and_meta():
    s = tt.TetrisSession(0)
    obs = s.observation()
    qs = tt.tetris_questions(obs)
    st = dict(obs, _session=s)
    xs = [C.TraceLatency(TetrisElTetris(), [1, 2, 3, 4], seed=7).decide(st, qs).meta["sim_latency_ms"]
          for _ in range(2)]
    assert xs[0] == xs[1]
    r = C.TraceLatency(TetrisElTetris(), [1e9], seed=0, skip_if_over=C.tetris_lock_bound).decide(st, qs)
    assert r.meta["skipped_call"] and r.choice() in {o["id"] for o in obs["options"]}
    assert set(r.answers) == set(qs)


def test_results_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    p = C.write_results("unit", {"x": float("nan"), "config": {"a": 1}}, quick=True)
    assert p == tmp_path / "quick" / "unit.json"
    d = C.load_results("unit", quick=True)
    assert d["x"] is None and d["config"] == {"a": 1} and d["quick"]
    m = d["machine"]
    assert len(m["loadavg"]) == 3 and m["cores"] and m["timestamp"] and "torch" in m["versions"]


def test_factory_and_champion(tmp_path):
    for n in ("random", "el-tetris", "search2", "deep", "deep-wide"):
        e = C.make_engine("tetris", n)
        assert e.name == n and C.engine_info(e)["engine"] == n
    assert C.make_engine("tetris", "deep-wide").beam1 == C.DEEP_WIDE_BEAMS[0]
    for n in ("random", "heuristic", "search2"):
        assert C.make_engine("backgammon", n).name == n
    with pytest.raises(ValueError):
        C.make_engine("tetris", "nope")
    # champion of a synthetic run (no dependency on the live training runs)
    from jev_arena.rsl.backgammon_rsl import BackgammonRSLPlugin
    from jev_arena.rsl.store import RunStore
    pl = BackgammonRSLPlugin(log=lambda *_: None)
    st = RunStore(tmp_path, "backgammon", "unit")
    st.save_generation(0, pl.save_payload(pl.init_model(0)), {}, None, True)
    st.save_generation(1, pl.save_payload(pl.init_model(1)), {}, 0, False)
    gen, model, sha = C.champion("backgammon", "unit", root=tmp_path)
    assert gen == 0 and sha == st.registry["generations"][0]["model_sha256"]
    assert C.load_jev("backgammon", "unit", 1, root=tmp_path).is_champion is False
    assert C.latest_runs("backgammon", tmp_path)["backgammon"][0]["champion"] == 0


def test_router_traced(monkeypatch):
    from jev_arena.engines.random_engine import RandomEngine
    real = C.make_engine

    def fake(game, name, **kw):                      # stand-in for the jev champion
        if name == "jev":
            e = RandomEngine(seed=0, name="jev")
            e.provenance = {"engine": "jev"}
            return e
        return real(game, name, **kw)

    monkeypatch.setattr(C, "make_engine", fake)
    traces = {"jev": [0.5], "el-tetris": [20.0]}
    r = C.traced_engine("tetris", "router:el-tetris:1.01", traces, seed=0)
    res = tt.play_episode(r, seed=3, level=5, max_pieces=10, questions=("action",))
    assert r.n_escalated > 0 and all(abs(l - 20.5) < 1e-9 or l == 0.5 for l in res["latencies"])


def test_viz_smoke(tmp_path, monkeypatch):
    from jev_arena.viz import boards, style
    style.apply_style()
    assert style.color_for("router:deep:0.4") == style.NAVY and style.color_for("jev-gen3") == style.TEAL
    assert style.color_for("llm-7b") == style.RED
    s = tt.TetrisSession(1)
    fig, ax = plt.subplots()
    o = s.legal_options()[0]
    pax = boards.render_tetris(s, ax, o.id, {x.id: 1.0 / len(s.legal_options()) for x in s.legal_options()})
    assert pax is not None
    fig2, ax2 = plt.subplots()
    boards.render_backgammon(bg.BackgammonSession(0).observation(), ax2)
    monkeypatch.setattr(style, "FIGURES", tmp_path / "f")
    assert all(p.exists() for p in style.savefig(fig2, "bg"))
    plt.close(fig)
    fr = boards.tetris_frames(TetrisElTetris(), 0, n_pieces=3, realtime=False)
    assert boards.save_gif(fr, boards.render_tetris_frame, "t", path=tmp_path / "t.gif").stat().st_size > 0
