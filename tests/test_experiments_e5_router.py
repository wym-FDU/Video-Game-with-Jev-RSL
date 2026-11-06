"""E5 helpers: sweep optimum, confidence summary, bandit memo reuse is exact."""
from jev_arena.experiments import common as C
from jev_arena.experiments import e2_realtime as E2
from jev_arena.experiments import e5_router as E5

TRACES = {"search2": [3.0, 40.0, 900.0], "jev": [0.3, 0.5]}


def _cell(t, ps, e, lv=0):
    return {"level": lv, "tau": t, "lines_mean": sum(ps.values()) / len(ps), "escalation_rate": e,
            "per_seed": ps}


def test_optimum_ties_prefer_fewer_escalations_and_paired_test():
    base = {"1": 5, "2": 6, "3": 4, "4": 5}
    cells = [_cell(0.0, base, 0.0), _cell(0.4, {"1": 7, "2": 9, "3": 6, "4": 7}, 0.3),
             _cell(0.8, {"1": 7, "2": 9, "3": 6, "4": 7}, 0.6)]
    opt = E5.optimum(cells)
    assert opt["0"]["tau"] == 0.4 and opt["overall"]["tau"] == 0.4
    assert opt["0"]["indistinguishable"] == [0.4, 0.8] and not opt["0"]["significant"]
    assert opt["0"]["paired_vs_best"]["0"]["significant"]               # +2, +3, +2, +2


def test_optimum_noisy_difference_is_not_significant():
    cells = [_cell(0.4, {"1": 10, "2": 2}, 0.1), _cell(0.6, {"1": 3, "2": 8}, 0.2)]
    o = E5.optimum(cells)["0"]
    assert o["tau"] == 0.4 and not o["significant"] and o["indistinguishable"] == [0.4, 0.6]


def test_bandit_verdict():
    tr = [{"tau": t, "seed": s, "reward": r} for t, s, r in
          [(0.2, 1, 5), (0.2, 2, 6), (0.2, 3, 4), (0.6, 1, 9), (0.6, 2, 11), (0.6, 3, 8)]]
    assert E5.bandit_verdict(tr, 0.6, n_memo=6)["verdict"] == "smoke-test"
    assert E5.bandit_verdict(tr, 0.6, n_memo=0)["verdict"] == "learned"     # +4, +5, +4
    tr2 = tr + [{"tau": 0.9, "seed": 1, "reward": 30}]                       # n=1 arm: cannot be beaten
    assert E5.bandit_verdict(tr2, 0.6, n_memo=0)["verdict"] == "not-separable"


def test_confidence_summary():
    eps = [{"conf_hist": [0] * 25 + [2] + [0] * 23 + [2]}]       # 2 at ~0.5, 2 at ~0.99
    c = E5.confidence_summary(eps)
    assert c["n"] == 4 and c["frac_below"]["0.6"] == 0.5 and c["frac_below"]["1.01"] == 1.0
    assert c["frac_ge_0.98"] == 0.5 and not c["dedup"]


def test_confidence_dedups_identical_episodes():
    ep = {"conf_hist": [0] * 25 + [2] + [0] * 24, "_conf": [(11, 0.51), (12, 0.52)]}
    c = E5.confidence_summary([ep, dict(ep), dict(ep)])                  # same episode at 3 levels
    assert c["n"] == 2 and c["n_decisions"] == 6 and c["dedup"]


def test_bandit_memo_is_exact():
    bank = E2.EngineBank(TRACES)
    seeds, lv, pieces = C.eval_seeds("tetris", 1), 29, 4
    memo = {}
    for tau in E5.TAUS:
        name = E5.router_name("search2", tau)
        for e in E2.run_cell(bank, name, lv, seeds, pieces):
            memo[(name, e["seed"], lv, pieces)] = e
    a = E5.bandit_level(bank, "search2", lv, 8, seeds, pieces, memo=memo)
    b = E5.bandit_level(bank, "search2", lv, 8, seeds, pieces, memo=None)
    key = lambda t: [(x["tau"], x["reward"], x["escalation_rate"]) for x in t["trajectory"]]
    assert key(a) == key(b)
    assert all(e.get("memo") for e in a["episodes"]) and not any(e.get("memo") for e in b["episodes"])
    assert a["summary"]["best_tau"] == b["summary"]["best_tau"]


# ------------------------------------------------------------- --board garbage

def test_exp_name_clean_default_unchanged():
    assert E5.exp_name() == "e5_router" and E5.exp_name("clean", False, "traces_wall") == "e5_router_wall"
    assert E5.exp_name("clean", True, "traces_wall") == "e5_router"
    assert E5.exp_name("garbage") == "e5_router_garbage"
    assert E5.exp_name("garbage", False, "traces_wall") == "e5_router_garbage_wall"
    assert E5.LEVELS == (0, 13, 19, 29) and E5.LEVELS_GARBAGE == (0, 9, 19, 29)


def test_garbage_cell_and_bandit_use_garbage_sessions():
    bank = E2.EngineBank(TRACES)
    seeds, lv, pieces = C.eval_seeds("tetris", 1), 19, 4
    memo = {}
    for tau in E5.TAUS:
        name = E5.router_name("search2", tau)
        for e in E2.run_cell(bank, name, lv, seeds, pieces, "garbage"):
            assert e["variant"] == "garbage"
            memo[(name, e["seed"], lv, pieces)] = e
    b = E5.bandit_level(bank, "search2", lv, 3, seeds, pieces, memo=None, variant="garbage")
    assert all(e["variant"] == "garbage" for e in b["episodes"])
    a = E5.bandit_level(bank, "search2", lv, 3, seeds, pieces, memo=memo, variant="garbage")
    key = lambda t: [(x["tau"], x["reward"]) for x in t["trajectory"]]
    assert key(a) == key(b)                                            # memo reuse exact on garbage too


def test_compare_baselines():
    s1 = {"1": 10, "2": 12, "3": 11}
    cells = [dict(_cell(0.0, s1, 0.0, 9), s2="deep"),
             dict(_cell(0.6, {"1": 14, "2": 17, "3": 15}, 0.3, 9), s2="deep"),
             dict(_cell(1.01, {"1": 13, "2": 15, "3": 15}, 0.9, 9), s2="deep")]
    base = [{"engine": "deep", "level": 9, "lines_mean": 4.0, "per_seed": {"1": 3, "2": 5, "3": 4}},
            {"engine": "jev", "level": 9, "lines_mean": 11.0, "per_seed": s1}]
    opt = {"deep": E5.optimum([c for c in cells])}
    cmp = E5.compare_baselines(cells, base, opt)["deep"]["9"]
    assert cmp["tau"] == 0.6
    assert set(cmp["vs"]) == {"router tau=0 (jev)", "router tau=1.01", "deep pure", "jev pure"}
    assert abs(cmp["vs"]["deep pure"]["mean"] - 34 / 3) < 1e-9 and cmp["vs"]["deep pure"]["ref_lines_mean"] == 4.0
    assert cmp["vs"]["router tau=0 (jev)"]["significant"]               # +4, +5, +4
    assert not cmp["vs"]["router tau=1.01"]["significant"] and not cmp["beats_all"]


def test_resolve_tau_per_board(tmp_path, monkeypatch):
    import json
    import pytest
    path = lambda name, quick=False: tmp_path / ("quick" if quick else "full") / f"{name}.json"
    monkeypatch.setattr(C, "results_path", path)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    for q in ("quick", "full"):
        (tmp_path / q).mkdir()
    opt = lambda t: {"optimum": {"deep-wide": {"overall": {"tau": t}}}, "engines": {"jev": {"sha256": "abc"}}}
    path("e5_router", True).write_text(json.dumps(opt(0.6)))
    assert E2.resolve_tau("auto", "deep-wide", "abc", board="garbage")[0] == 0.6        # clean fallback
    path("e5_router_garbage", True).write_text(json.dumps(opt(0.9)))
    tau, info = E2.resolve_tau("auto", "deep-wide", "abc", board="garbage")
    assert tau == 0.9 and "e5_router_garbage" in info["source"]
    assert E2.resolve_tau("auto", "deep-wide", "abc")[0] == 0.6                          # clean unaffected
    path("e5_router_garbage", False).write_text(json.dumps({"sweep": {}}))               # garbage run in progress
    tau, info = E2.resolve_tau("auto", "deep-wide", "abc", board="garbage")
    assert tau == 0.6 and any("no optimum yet" in r for r in info["rejected"])
    with pytest.raises(ValueError):
        E2.resolve_tau("auto", board="hard")
