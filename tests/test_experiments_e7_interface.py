"""E7: answer classification, per-state evaluation with fake LLM backends, summaries."""
import pytest

from jev_arena.engines.heuristic_tetris import TetrisElTetris
from jev_arena.engines.llm_mlx import Generation, MLXLLMEngine
from jev_arena.experiments import e1_latency as E1
from jev_arena.experiments import e7_interface as E


@pytest.fixture(scope="module")
def states():
    return E1.sample_states("tetris", 4)


def _llm(text, style="index"):
    return MLXLLMEngine("fake", style=style, generate_fn=lambda s, u, m, p: Generation(text, 100, 2))


def test_classify():
    opts = {"a": "A"}
    assert E.classify("a", opts, {"parse_ok": True, "parse_error": None}) == "ok"
    assert E.classify(None, opts, {"parse_ok": False, "parse_error": "out_of_range"}) == "invalid"
    assert E.classify(None, opts, {"parse_ok": False, "parse_error": "no_json_object"}) == "parse_fail"
    assert E.classify("zz", opts, {}) == "invalid" and E.classify("a", opts, {}) == "ok"


def test_evaluate_and_summarize(states):
    ref = [TetrisElTetris().decide(*s.request(heads=False)).choice() for s in states]
    typed = E.summarize(E.evaluate(TetrisElTetris(), states, ref, ref))
    assert typed["valid_rate"] == 1.0 and typed["agree"] == 1.0 and typed["generated_tokens"]["mean"] == 0
    bad = E.summarize(E.evaluate(_llm("I would pick the left side"), states, ref, ref))
    assert bad["parse_fail_rate"] == 1.0 and bad["agree"] == 0.0 and bad["parse_errors"] == {"no_integer": 4}
    oor = E.summarize(E.evaluate(_llm("999"), states, ref, ref))
    assert oor["invalid_rate"] == 1.0 and oor["valid_rate"] == 0.0
    js = E.evaluate(_llm('{"choice": 1, "reason": "flat"}', "json"), states, ref, ref)
    assert all(r["status"] == "ok" for r in js) and E.summarize(js)["generated_tokens"]["mean"] == 2
    s = E.summarize(js)
    assert 0 <= s["agree_ci95_wilson"][0] <= s["agree"] <= s["agree_ci95_wilson"][1] <= 1
    assert s["n_games"] == 1 and s["agree_ci95"] == [None, None]          # one game: no cluster CI
    assert s["first_position_rate"] == 1.0 and 0 < s["chance"] < 1


def test_wilson():
    lo, hi = E.wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.2 < hi < 0.35
    assert E.wilson(0, 0) == (None, None)


def test_cluster_ci_wider_than_wilson():
    vals = [1] * 10 + [0] * 10                       # two games, perfectly clustered
    lo, hi = E.cluster_ci(vals, [0] * 10 + [1] * 10)
    wlo, whi = E.wilson(10, 20)
    assert lo <= wlo and hi >= whi and E.cluster_ci([1, 0], [0, 0]) == (None, None)
    assert E.cluster_ci([1, 1, 1], [0, 1, 2]) == (1.0, 1.0)


def test_greedy_answer_overrides_logit_argmax():
    from jev_arena.jev import ChoiceAnswer
    ans = ChoiceAnswer("b", {"a": 0.4, "b": 0.6}, 0.2)
    meta = {"prob_source": "digit_logits", "greedy_choice": "a", "raw": "1", "shown_position": 2}
    assert E.greedy_answer(ans, meta) == ("a", 1)
    assert E.greedy_answer(ans, {"prob_source": "one_hot", "shown_position": 2}) == ("b", 2)


def test_random_order_truncation_paired_and_plot(states, tmp_path, monkeypatch):
    ref = [TetrisElTetris().decide(*s.request(heads=False)).choice() for s in states]
    rows = E.evaluate(TetrisElTetris(), states, ref, ref, max_seconds=0.0, min_rows=2, order_seed=1)
    assert len(rows) == 2 and [r["state"] for r in rows] == E1.eval_order(range(4), 1)[:2]
    full = E.evaluate(TetrisElTetris(), states, ref, ref)
    pv = E.paired(rows, full)
    assert pv["n"] == 2 and pv["diff"] == 0.0 and E.summarize(full)["n_games"] >= 1
    from jev_arena.viz import style
    monkeypatch.setattr(style, "FIGURES", tmp_path)
    res = {"n": 4, "games": {
        "tetris": {"engines": {"jev": {"summary": E.summarize(full)}}},
        "backgammon": {"engines": {"jev": {"error": "X", "summary": {}}}}}}
    assert E.plot(res, True)                             # empty backgammon row: no crash
