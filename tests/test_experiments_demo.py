"""Demo helpers: race recording under trace latency (skip-equivalence), stats, figures."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

from jev_arena.engines.heuristic_tetris import TetrisElTetris  # noqa: E402
from jev_arena.experiments import common as C  # noqa: E402
from jev_arena.experiments import demo as D  # noqa: E402
from jev_arena.viz import style as S  # noqa: E402


def _traced(skip: bool, samples):
    eng = TetrisElTetris(name="el-tetris")
    return C.TraceLatency(eng, samples, seed=3, skip_if_over=C.tetris_lock_bound if skip else None)


def test_record_race_skip_equivalent():
    samples = [5.0, 900.0, 3000.0]                  # some fit before the lock, some never do
    a = D.record_tetris(_traced(True, samples), seed=11, n_pieces=25)
    b = D.record_tetris(_traced(False, samples), seed=11, n_pieces=25)
    key = lambda fs: [(f["reason"], f["latency_ms"], f["executed"], f["lines"]) for f in fs]  # noqa: E731
    assert key(a) == key(b)
    assert any(f["reason"] == "locked_before_answer" for f in a)
    assert all(f["skipped_call"] == (f["reason"] == "locked_before_answer") for f in a
               if f["latency_ms"] == 3000.0)


def test_race_stats_counts():
    eng = _traced(True, [3000.0])
    fr = D.record_tetris(eng, seed=5, n_pieces=10)
    st = D.race_stats(fr, eng)
    assert st["pieces"] == len(fr) and sum(st["reasons"].values()) == len(fr)
    assert st["n_skipped"] == st["reasons"].get("locked_before_answer", 0) == len(fr)
    json.dumps(st)                                  # JSON-safe


def _trace_file(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({
        "traces": {"tetris": {"deep-wide": [169.0], "llm-1.5b": [1339.0]}},
        "traces_wall": {"tetris": {"deep-wide": [1188.0], "llm-1.5b": [1339.0]}},
        "traces_cpu": {"tetris": {"deep-wide": [169.0], "llm-1.5b": [93.0]}},
        "sources": {"tetris:deep-wide": {"metric": "cpu"}, "tetris:llm-1.5b": {"metric": "wall"}}}))
    return p


def test_get_traces_one_clock(tmp_path):
    """Review #1: every race engine is charged on the same clock unless 'mixed' is asked for."""
    p, quiet = _trace_file(tmp_path), (lambda *a: None)
    names = ["deep-wide", "llm-1.5b"]
    tr, src = D.get_traces(names, str(p), n_inline=2, run=None, log=quiet)          # default: wall
    assert tr == {"deep-wide": [1188.0], "llm-1.5b": [1339.0]}
    assert {src[n]["metric"] for n in names} == {"wall"} and src["deep-wide"]["source"] == str(p)
    tr, src = D.get_traces(names, str(p), 2, None, quiet, metric="cpu")
    assert tr["llm-1.5b"] == [93.0] and {src[n]["metric"] for n in names} == {"cpu"}
    tr, src = D.get_traces(names, str(p), 2, None, quiet, metric="mixed")
    assert tr["deep-wide"] == [169.0] and src["deep-wide"]["metric"] == "cpu" and src["llm-1.5b"]["metric"] == "wall"


def test_danger_check():
    """Review #2: a head stuck near 1 on a game that never topped out is flagged."""
    assert not D.danger_check([0.99] * 100, topped_out=False)["ok"]
    assert D.danger_check([0.99] * 100, topped_out=True)["ok"]
    assert D.danger_check([0.01] * 90 + [0.95] * 10, topped_out=False)["ok"]
    assert not D.danger_check([0.0] * 50, topped_out=True)["ok"]


def test_reason_labels_cover_session_reasons():
    """Review #6: every reason the Tetris session can emit has a label and colour (demo + viewer)."""
    import re
    from pathlib import Path
    import jev_arena.games.tetris as tt
    src = Path(tt.__file__).read_text()
    emitted = {r for r in ("executed", "locked_before_answer", "locked_during_input", "path_diverted",
                           "path_blocked", "invalid_option") if f'"{r}"' in src}
    assert "locked_during_input" in emitted
    assert emitted <= set(D.REASON_TEXT) and emitted <= set(D.REASON_COLOR)
    js = (Path(D.__file__).parents[1] / "web" / "static" / "app.js").read_text()
    keys = set(re.findall(r"(\w+): \[\"", js.split("const REASON", 1)[1].split("};", 1)[0]))
    assert emitted <= keys


def test_inline_trace_and_figures(tmp_path, monkeypatch):
    states = D.trace_states(2)
    m = D.inline_trace("el-tetris", states)
    assert m["metric"] == "cpu" and len(m["samples"]) == len(states)
    assert D.inline_trace("el-tetris", states, metric="wall")["metric"] == "wall"
    monkeypatch.setattr(S, "FIGURES", tmp_path)
    S.apply_style()
    D.fig_architecture("arch")
    eng = _traced(True, [5.0, 3000.0])
    frames = {"a": D.record_tetris(eng, 2, 4), "b": D.record_tetris(_traced(True, [3000.0]), 2, 3)}
    import matplotlib.pyplot as plt
    fig = plt.figure()
    D.draw_race(fig, ["a", "b"], frames, 3, "t", {"a": "wall, E1 trace"})     # 'b' frozen past its end
    S.savefig(fig, "race", formats=("png",))
    assert (tmp_path / "arch.png").exists() and (tmp_path / "race.png").exists()
