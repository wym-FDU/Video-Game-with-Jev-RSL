"""Tests for the generic RSL core: store, gate, router, bandit, generation loop."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from jev_arena.jev import Choice, ChoiceAnswer, DecisionResult, Noul, NoulAnswer, choice_answer
from jev_arena.rsl.gate import binom_sf, paired_test, t_quantile, wilson_interval, win_rate_test
from jev_arena.rsl.loop import final_check, gate_seeds, heldout_seeds, run_rsl, train_seeds
from jev_arena.rsl.router import (LatencyModel, RouterEngine, UCBThresholdBandit,
                                  backgammon_deadline, run_bandit, tetris_deadline)
from jev_arena.rsl.store import RunStore, sha256_file


# ------------------------------------------------------------------ gate

def test_binom_exact_small_and_large():
    assert binom_sf(3, 3) == pytest.approx(1 / 8)
    assert binom_sf(8, 10) == pytest.approx(sum(math.comb(10, i) for i in range(8, 11)) / 1024)
    assert binom_sf(0, 5) == 1.0 and binom_sf(6, 5) == 0.0
    assert binom_sf(5000, 10000) == pytest.approx(0.5 + math.comb(10000, 5000) / 2 ** 10001, rel=1e-9)
    assert binom_sf(5300, 10000) < 1e-8
    assert win_rate_test(60, 100) == pytest.approx(binom_sf(60, 100))
    assert win_rate_test(30, 100, p0=0.3) == pytest.approx(0.53766, abs=1e-4)


def test_wilson():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35


def test_paired_test_promotes_and_rejects():
    rng = np.random.default_rng(0)
    good = paired_test(rng.normal(0.5, 1.0, 200))
    assert good["promote"] and good["ci_low"] > 0 and good["p_sign"] < 0.05 and good["p_boot"] < 0.05
    bad = paired_test(rng.normal(0.0, 1.0, 200))
    assert not bad["promote"]
    assert not paired_test([1.0, 2.0, 3.0], min_effect=5.0)["promote"]
    r = paired_test([1, 0, 0, -1, 2])
    assert (r["wins"], r["losses"], r["ties"], r["n"]) == (2, 1, 2, 5)
    assert r["p_sign"] == pytest.approx(0.5)
    empty = paired_test([])
    assert not empty["promote"] and empty["mean"] is None
    assert not paired_test([5.0])["promote"]                     # n < 2 never promotes
    assert paired_test([1.0, 2.0], seed=3) == paired_test([1.0, 2.0], seed=3)
    with pytest.raises(ValueError):
        paired_test([1.0], rule="t")


def test_t_quantile():
    for p, df, ref in [(0.95, 5, 2.0150), (0.95, 19, 1.7291), (0.975, 99, 1.9842),
                       (0.05, 9, -1.8331), (0.975, 30, 2.0423)]:
        assert t_quantile(p, df) == pytest.approx(ref, abs=2e-3)


def _promote_rate(gen, rule, runs=600, n_boot=1000):
    return np.mean([paired_test(gen(np.random.default_rng(i)), n_boot=n_boot, seed=i,
                                rule=rule)["promote"] for i in range(runs)])


@pytest.mark.parametrize("name,gen", [
    ("normal_n20", lambda r: r.normal(0, 1, 20)),
    ("normal_n100", lambda r: r.normal(0, 1, 100)),
    ("ties_n200", lambda r: r.choice([-2.0, 0.0, 2.0], 200)),
    ("bg_two_games_n200", lambda r: np.where(r.random((200, 2)) < 0.5, 1, -1).sum(1)),
])
def test_gate_false_promotion_rate_is_alpha(name, gen):
    # 600 null runs: binomial sd at 5 % is ~0.9 %; old double rule was 1.5-3 %
    fpr = _promote_rate(gen, "boot")
    assert 0.025 <= fpr <= 0.08, (name, fpr)
    assert _promote_rate(gen, "both") <= fpr


def test_gate_power():
    # dice-matched backgammon pairs, candidate win rate 0.55, 500 pairs -> power ~0.9
    pw = _promote_rate(lambda r: np.where(r.random((500, 2)) < 0.55, 1, -1).sum(1), "boot",
                       runs=200)
    assert pw > 0.8
    assert _promote_rate(lambda r: r.normal(0.3, 1.0, 100), "boot", runs=200) > 0.8


# ----------------------------------------------------------------- store

def test_store_roundtrip_and_resume(tmp_path):
    s = RunStore(tmp_path, "toy", "r1")
    s.write_json("config", {"a": 1, "arr": np.arange(3)})
    s.save_generation(0, {"w": [1.0, 2.0]}, {"bench": {"x": np.float32(1.5)}}, None, True, "init")
    s.save_generation(1, {"w": [3.0]}, {"bench": {"x": 2.0}}, 0, False)
    s.append_jsonl("episodes", [{"ep": 0}, {"ep": 1}])
    s.append_jsonl("episodes", [{"ep": 2}])
    assert s.champion() == (0, {"w": [1.0, 2.0]})
    s2 = RunStore(tmp_path, "toy", "r1")                         # reopen = resume
    assert [e["gen"] for e in s2.history()] == [0, 1] and s2.last_gen() == 1
    assert s2.load_generation(1) == {"w": [3.0]}
    s2.set_champion(1)
    reg = json.loads((tmp_path / "toy" / "r1" / "registry.json").read_text())
    assert reg["champion"] == 1 and reg["game"] == "toy" and reg["run_id"] == "r1"
    e = reg["generations"][0]
    assert set(e) >= {"gen", "parent", "promoted", "metrics", "model_path", "model_sha256",
                      "created_at", "notes"}
    assert e["model_sha256"] == sha256_file(s2.dir / e["model_path"])
    assert [r["ep"] for r in s2.read_jsonl("episodes")] == [0, 1, 2]
    assert s2.read_json("config")["arr"] == [0, 1, 2]
    assert not list(s2.dir.rglob("*.tmp"))
    with pytest.raises(ValueError):
        _wrong_game(tmp_path)
    assert RunStore(tmp_path, "toy").run_id != "r1"


def test_store_strict_json_no_nan(tmp_path):
    s = RunStore(tmp_path, "toy", "nan")
    b = UCBThresholdBandit()
    s.write_json("m", {"gate": paired_test([]), "bandit": b.state_dict(),
                       "x": np.array([1.0, np.nan]), "y": float("inf"), "t": (1, 2)})
    s.save_generation(0, {}, {"gate": {"mean": math.nan}}, None, True)
    s.append_jsonl("l", [{"v": math.nan, "w": np.float32(np.inf)}])
    for f in ["m.json", "registry.json", "gen_000/metrics.json", "l.jsonl"]:
        txt = (s.dir / f).read_text()
        assert "NaN" not in txt and "Infinity" not in txt
        for line in txt.splitlines() if f.endswith(".jsonl") else [txt]:
            json.loads(line, parse_constant=lambda c: pytest.fail(f"{f}: {c}"))
    m = s.read_json("m")
    assert m["x"] == [1.0, None] and m["y"] is None and m["t"] == [1, 2]
    b2 = UCBThresholdBandit()
    b2.load_state_dict(m["bandit"])
    assert b2.lo == math.inf and b2.hi == -math.inf


def test_jsonl_truncated_tail_and_repair(tmp_path):
    s = RunStore(tmp_path, "toy", "trunc")
    s.append_jsonl("x", [{"a": 1}])
    with open(s.dir / "x.jsonl", "a") as f:
        f.write('{"a": 2, "b"')                                   # crash mid-append
    assert s.read_jsonl("x") == [{"a": 1}]
    s.append_jsonl("x", [{"a": 3}])                               # partial line is repaired
    assert s.read_jsonl("x") == [{"a": 1}, {"a": 3}]
    assert (s.dir / "x.jsonl").read_text() == '{"a": 1}\n{"a": 3}\n'
    (s.dir / "y.jsonl").write_text('{"a": 1}\n{"bad"\n{"a": 2}\n')   # mid-file damage still raises
    with pytest.raises(json.JSONDecodeError):
        s.read_jsonl("y")


def test_jsonl_gen_tagging_and_drop(tmp_path):
    s = RunStore(tmp_path, "toy", "tags")
    s.append_jsonl("e", [{"i": 0}])
    s.gen = 1
    s.append_jsonl("e", [{"i": 1}, {"i": 2, "gen": 7}])
    s.gen = 2
    s.append_jsonl("e", [{"i": 3}])
    assert [r.get("gen") for r in s.read_jsonl("e")] == [None, 1, 7, 2]
    assert s.drop_records_after(1) == 2
    assert s.read_jsonl("e") == [{"i": 0}, {"gen": 1, "i": 1}]


def _wrong_game(tmp_path):
    d = tmp_path / "other" / "r1"
    d.mkdir(parents=True)
    (d / "registry.json").write_text((tmp_path / "toy" / "r1" / "registry.json").read_text())
    RunStore(tmp_path, "other", "r1")


# ---------------------------------------------------------------- router

@dataclass
class FakeEngine:
    probs: list[float]
    name: str = "fake"
    sim_ms: float | None = None
    calls: int = 0
    seen: list = field(default_factory=list)

    def decide(self, state, questions):
        self.calls += 1
        self.seen.append(sorted(questions))
        ans = {}
        for k, q in questions.items():
            ans[k] = (choice_answer(list(q.options), self.probs) if isinstance(q, Choice)
                      else NoulAnswer(0.25))
        meta = {} if self.sim_ms is None else {"sim_latency_ms": self.sim_ms}
        return DecisionResult(ans, self.name, 0.01, meta)


QS = {"action": Choice("pick", {"a": "A", "b": "B", "c": "C"}), "danger": Noul("bad")}


class AnsEngine:
    """Returns a fixed answers dict (possibly invalid) with optional sim latency."""

    def __init__(self, answers, name="ans", sim_ms=None):
        self.answers, self.name, self.sim_ms, self.calls = answers, name, sim_ms, 0

    def decide(self, state, questions):
        self.calls += 1
        ms = self.sim_ms() if callable(self.sim_ms) else self.sim_ms
        return DecisionResult(dict(self.answers), self.name, 0.01,
                              {} if ms is None else {"sim_latency_ms": ms})


def test_router_escalation_and_heads():
    s1 = FakeEngine([0.4, 0.35, 0.25], "s1")         # low confidence, picks a
    s2 = FakeEngine([0.0, 1.0, 0.0], "s2")           # picks b
    r = RouterEngine(s1, s2, tau=0.5, deadline_fn=lambda s: None)
    res = r.decide({}, QS)
    assert res.choice() == "b" and res.meta["escalated"] and s2.seen == [["action"]]
    assert res.answers["danger"].noul == 0.25 and "sim_latency_ms" not in res.meta
    r.tau = 0.0
    res = r.decide({}, QS)
    assert res.choice() == "a" and not res.meta["escalated"] and s2.calls == 1
    assert r.escalation_rate == 0.5


@pytest.mark.parametrize("bad", [ChoiceAnswer("zz", {"zz": 1.0}, 1.0),           # unknown id
                                 ChoiceAnswer("b", {"b": 0.9, "zz": 0.1}, 0.8),  # stray key
                                 ChoiceAnswer(None, {}, 0.0), NoulAnswer(0.5)])
def test_router_rejects_invalid_s2_answer(bad):
    s1 = FakeEngine([0.4, 0.35, 0.25], "s1")
    r = RouterEngine(s1, AnsEngine({"action": bad}, "s2"), tau=0.8, deadline_fn=lambda s: None)
    res = r.decide({}, QS)
    assert res.meta["escalated"] and res.meta["s2_fallback"]
    assert res.choice() == "a" and set(res.answers["action"].probabilities) == {"a", "b", "c"}
    assert r.n_s2_invalid == 1
    assert res.meta["s2_invalid"] == (isinstance(bad, ChoiceAnswer) and bad.choice is not None)


@pytest.mark.parametrize("s1_answers", [{}, {"action": ChoiceAnswer(None, {}, 0.0)},
                                        {"action": NoulAnswer(0.9)}])
def test_router_missing_s1_action_escalates(s1_answers):
    s2 = FakeEngine([0.0, 0.0, 1.0], "s2")
    r = RouterEngine(AnsEngine(s1_answers, "s1"), s2, tau=0.1, deadline_fn=lambda s: None)
    res = r.decide({}, QS)
    assert res.meta["escalated"] and res.meta["confidence"] == 0.0 and res.choice() == "c"


def test_router_no_options_does_not_escalate():
    s2 = FakeEngine([1.0], "s2")
    r = RouterEngine(AnsEngine({"action": ChoiceAnswer(None, {}, 0.0)}, "s1"), s2, tau=1.01,
                     deadline_fn=lambda s: None)
    res = r.decide({}, {"action": Choice("pass", {})})
    assert not res.meta["escalated"] and s2.calls == 0 and res.choice() is None


def test_router_deadline_skip_and_latency_model():
    s1 = FakeEngine([0.5, 0.5, 0.0], "s1", sim_ms=10.0)
    s2 = FakeEngine([1.0, 0.0, 0.0], "s2", sim_ms=100.0)
    lm = LatencyModel(prior_ms=20.0, min_obs=5, q_min_obs=5, warmup=0)
    r = RouterEngine(s1, s2, tau=1.01, deadline_fn=lambda s: s["dl"], s2_latency=lm, safety_ms=5)
    res = r.decide({"dl": 30.0}, QS)                 # 30 - 10 = 20 < 20 + 5 -> skip
    assert res.meta["skipped_for_deadline"] and not res.meta["escalated"] and s2.calls == 0
    assert res.meta["sim_latency_ms"] == 10.0
    res = r.decide({"dl": 40.0}, QS)                 # 30 > 25 -> escalate
    assert res.meta["escalated"] and res.meta["sim_latency_ms"] == 110.0
    assert len(lm) == 1 and lm.predict() == 20.0     # prior until 5 obs
    for _ in range(4):
        r.decide({"dl": None}, QS)
    assert lm.predict() == pytest.approx(100.0)
    res = r.decide({"dl": 40.0}, QS)                 # predicted 100 ms now -> skip
    assert res.meta["skipped_for_deadline"] and r.n_skipped == 2
    assert r.n_low_conf == r.n_escalated + r.n_skipped == 7


def test_router_cold_start_does_not_block_escalation():
    lats = iter([300.0] + [10.0] * 10_000)          # cold first S2 call (model load / JIT)
    s1 = FakeEngine([0.4, 0.3, 0.3], "s1", sim_ms=1.0)
    s2 = AnsEngine({"action": choice_answer(["a", "b", "c"], [1.0, 0.0, 0.0])}, "s2",
                   sim_ms=lambda: next(lats))
    r = RouterEngine(s1, s2, tau=0.8, deadline_fn=lambda s: s["dl"])
    for _ in range(5):
        r.decide({"dl": None}, QS)
    r.reset_stats()
    for _ in range(1000):
        r.decide({"dl": 100.0}, QS)
    assert r.s2_latency.predict() == pytest.approx(10.0) and r.n_escalated == 1000
    # even without warm-up drop, the median phase recovers after a few observations
    lm = LatencyModel(warmup=0)
    for x in [300.0, 10.0, 10.0]:
        lm.update(x)
    assert lm.predict() == 10.0


def test_router_mixed_sim_and_wall_latency():
    import time as _t

    class SlowS2:
        name = "slow"

        def decide(self, state, questions):
            _t.sleep(0.02)
            return DecisionResult({"action": choice_answer(["a", "b", "c"], [0, 1, 0])}, "slow", 20.0)

    lm = LatencyModel(warmup=0, min_obs=1)
    r = RouterEngine(FakeEngine([0.4, 0.3, 0.3], "s1", sim_ms=3.0), SlowS2(), 0.9,
                     lambda s: None, s2_latency=lm)
    res = r.decide({}, QS)
    # S1 simulated (3 ms) + S2 measured wall time (>= 20 ms) -> sim_latency_ms is their sum
    assert res.meta["s1_latency_ms"] == 3.0 and res.meta["s2_latency_ms"] >= 19.0
    assert res.meta["sim_latency_ms"] == pytest.approx(3.0 + res.meta["s2_latency_ms"])
    assert lm.predict() == pytest.approx(res.meta["s2_latency_ms"])
    assert res.latency_ms >= res.meta["s2_latency_ms"]


def test_latency_model_ring_and_quantile():
    lm = LatencyModel(prior_ms=7.0, window=200)
    assert lm.predict() == 7.0
    for x in range(1000):
        lm.update(float(x))
    assert lm.n_warmup == 1
    assert len(lm) == 200 and lm.predict() == pytest.approx(np.quantile(np.arange(800, 1000), 0.9))
    lm = LatencyModel(warmup=0, min_obs=3, q_min_obs=20)
    for x in [1.0, 2.0, 100.0]:
        lm.update(x)
    assert lm.predict() == 2.0                        # median phase


def test_deadline_helpers():
    assert tetris_deadline({"realtime": False, "time_to_lock_ms": 900, "input_ms": 16.7}) is None
    assert tetris_deadline({"realtime": True, "time_to_lock_ms": 900, "input_ms": 10}) == 840
    assert backgammon_deadline({"move_time_ms": None}) is None
    assert backgammon_deadline({"move_time_ms": 250}) == 250.0


def test_router_on_real_tetris():
    from jev_arena.engines.heuristic_tetris import TetrisElTetris
    from jev_arena.engines.search_tetris import TetrisSearch
    from jev_arena.games.tetris import play_episode
    r = RouterEngine(TetrisElTetris(temperature=10.0), TetrisSearch(), tau=0.5,
                     deadline_fn=tetris_deadline)
    out = play_episode(r, seed=1, level=5, max_pieces=40)
    assert out["pieces"] > 0 and r.n_decisions >= out["pieces"]
    assert 0 < r.n_escalated and r.n_low_conf == r.n_escalated + r.n_skipped
    assert r.n_s2_invalid == 0
    r0 = RouterEngine(TetrisElTetris(temperature=10.0), TetrisSearch(), tau=0.0,
                      deadline_fn=tetris_deadline)
    play_episode(r0, seed=1, level=5, max_pieces=10)
    assert r0.n_escalated == 0


# ---------------------------------------------------------------- bandit

def test_bandit_plays_all_then_exploits():
    b = UCBThresholdBandit(seed=0)
    for i in range(len(b.arms)):
        assert b.select() == i
        b.update(i, 0.0)
    rewards = {0: 1.0, 1: 2.0, 2: 10.0, 3: 3.0, 4: 1.0, 5: 0.0}
    rng = np.random.default_rng(0)
    for _ in range(300):
        i = b.select()
        b.update(i, rewards[i] + rng.normal(0, 0.5))
    assert b.best_arm() == 2 and b.counts[2] > 150
    sd = json.loads(json.dumps(b.state_dict(), allow_nan=False))
    b2 = UCBThresholdBandit()
    b2.load_state_dict(sd)
    assert [b2.select() for _ in range(5)] == [b.select() for _ in range(5)]
    assert b.summary()["best_tau"] == b.arms[2]


def test_run_bandit_generic_and_seeds_per_arm():
    s2 = FakeEngine([1.0, 0.0, 0.0], "s2")

    def make(tau):
        return RouterEngine(FakeEngine([0.5, 0.3, 0.2]), s2, tau, lambda s: None)

    def play(eng, seed):
        return float(sum(eng.decide({}, QS).choice() == "a" for _ in range(5)))

    seeds = [10, 11, 12]
    traj = run_bandit(make, play, episodes=40, seeds=seeds)
    assert len(traj) == 40 and {t["arm"] for t in traj[:6]} == set(range(6))
    assert set(traj[0]) >= {"episode", "arm", "tau", "seed", "reward", "escalation_rate"}
    assert traj[0]["escalation_rate"] == 0.0 and traj[5]["escalation_rate"] == 1.0
    for arm in range(6):                  # every arm cycles through the same seed list
        got = [t["seed"] for t in traj if t["arm"] == arm]
        assert got == [seeds[k % 3] for k in range(len(got))]


# ------------------------------------------------------------------ loop

@dataclass
class ToyPlugin:
    """Model = float skill; improve adds a noisy step; paired diffs ~ N(cand - champ, 1).

    Pair noise is drawn from the loop-provided seeds (common random numbers per seed).
    """
    game: str = "toy"
    step: float = 0.3
    improves: list = field(default_factory=list)
    eval_seeds: list = field(default_factory=list)
    log_records: bool = False

    def init_model(self, seed):
        return 0.0

    def improve(self, champion, gen, rng, store):
        self.improves.append((gen, champion))
        if self.log_records:
            store.append_jsonl("episodes", [{"i": k} for k in range(3)])
        return champion + rng.normal(self.step, 0.5), {"step": gen}

    def paired_eval(self, candidate, champion, gen, seeds=None):
        self.eval_seeds.append(list(seeds))
        return [candidate - champion + np.random.default_rng(sd).normal(0, 1.0) for sd in seeds]

    def benchmark(self, model, gen):
        return {"skill": float(model)}

    def save_payload(self, model):
        return {"v": float(model)}

    def load_payload(self, payload):
        return payload["v"]


@dataclass
class LegacyPlugin(ToyPlugin):
    """paired_eval without ``seeds`` (old protocol)."""

    def paired_eval(self, candidate, champion, gen):
        return list(candidate - champion + np.random.default_rng(gen).normal(0, 1.0, 100))


def test_seed_plan_disjoint():
    held, rng = set(heldout_seeds(10_000)), np.random.default_rng(0)
    gate = {s for g in range(100) for s in gate_seeds(g, 10_000)}
    train = set(train_seeds(rng, 10_000))
    assert len(gate) == 10 ** 6 and not (held & gate) and not (held & train) and not (gate & train)
    with pytest.raises(ValueError):
        gate_seeds(0, 10, start=9_995)


def test_run_rsl_promotion_registry_and_resume(tmp_path):
    p = ToyPlugin()
    logs: list[str] = []
    s = RunStore(tmp_path, "toy", "run")
    hist = run_rsl(p, 3, s, seed=0, log=logs.append, gate_pairs=100)
    assert [h["gen"] for h in hist] == [0, 1, 2, 3] and len(logs) == 4
    assert hist[0]["promoted"] and hist[0]["parent"] is None
    assert p.eval_seeds == [gate_seeds(g, 100) for g in (1, 2, 3)]
    for gen, champ in p.improves:         # improve always applied to the current champion
        assert champ == pytest.approx(s.load_generation(hist[gen]["parent"])["v"])
    assert hist[s.registry["champion"]]["promoted"]
    for h in hist[1:]:
        m = h["metrics"]
        assert set(m) >= {"train", "gate", "bench", "promoted", "time_s"}
        assert m["promoted"] == h["promoted"] == m["gate"]["promote"]
        assert not m["gate"]["forced_first"] and m["gate"]["rule"] == "boot"
    assert s.read_json("rsl_config")["gate_pairs"] == 100
    # resume: reopen and continue to gen 5, earlier entries untouched
    p2 = ToyPlugin()
    hist2 = run_rsl(p2, 5, RunStore(tmp_path, "toy", "run"), seed=0, log=logs.append,
                    gate_pairs=100)
    assert [h["gen"] for h in hist2] == list(range(6)) and [g for g, _ in p2.improves] == [4, 5]
    assert hist2[:4] == hist and "resume" in logs[4]
    # deterministic: a fresh run reproduces the same gates; another seed does not
    hist3 = run_rsl(ToyPlugin(), 5, RunStore(tmp_path, "toy", "fresh"), seed=0,
                    log=lambda _: None, gate_pairs=100)
    assert [h["metrics"]["gate"] for h in hist3[1:]] == [h["metrics"]["gate"] for h in hist2[1:]]
    hist4 = run_rsl(ToyPlugin(), 2, RunStore(tmp_path, "toy", "other"), seed=1,
                    log=lambda _: None, gate_pairs=100)
    assert hist4[1]["metrics"]["gate"] != hist3[1]["metrics"]["gate"]


def test_run_rsl_resume_config_mismatch_raises(tmp_path):
    run_rsl(ToyPlugin(), 2, RunStore(tmp_path, "toy", "cfg"), seed=0, log=lambda _: None,
            gate_pairs=50, config={"lr": 1e-3})
    for kw in [dict(seed=99), dict(alpha=0.01), dict(min_effect=0.1), dict(n_boot=100),
               dict(gate_rule="sign"), dict(config={"lr": 1e-2})]:
        args = dict(seed=0, gate_pairs=50, config={"lr": 1e-3}) | kw
        with pytest.raises(ValueError, match="different config"):
            run_rsl(ToyPlugin(), 4, RunStore(tmp_path, "toy", "cfg"), log=lambda _: None, **args)
    hist = run_rsl(ToyPlugin(), 3, RunStore(tmp_path, "toy", "cfg"), seed=0, log=lambda _: None,
                   gate_pairs=50, config={"lr": 1e-3})
    assert hist[-1]["gen"] == 3


def test_run_rsl_crash_drops_partial_generation_records(tmp_path):
    class Crash(ToyPlugin):
        def benchmark(self, model, gen):
            if gen == 2:
                raise RuntimeError("boom")
            return super().benchmark(model, gen)

    s = RunStore(tmp_path, "toy", "crash")
    with pytest.raises(RuntimeError):
        run_rsl(Crash(log_records=True), 3, s, log=lambda _: None, gate_pairs=20)
    assert [r["gen"] for r in s.read_jsonl("episodes")] == [1, 1, 1, 2, 2, 2]
    logs: list[str] = []
    run_rsl(ToyPlugin(log_records=True), 3, RunStore(tmp_path, "toy", "crash"), log=logs.append,
            gate_pairs=20)
    assert [r["gen"] for r in s.read_jsonl("episodes")] == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert any("dropped 3" in l for l in logs)


def test_run_rsl_rejects_bad_candidates(tmp_path):
    p = ToyPlugin(step=-1.0)
    hist = run_rsl(p, 3, RunStore(tmp_path, "toy", "bad"), log=lambda _: None, gate_pairs=100)
    assert not any(h["promoted"] for h in hist[1:])
    assert all(h["parent"] == 0 for h in hist[1:])
    assert all(c == 0.0 for _, c in p.improves)


def test_run_rsl_first_promotion_needs_noninferiority(tmp_path):
    @dataclass
    class Null(ToyPlugin):        # candidate == champion: diffs pure noise
        def improve(self, champion, gen, rng, store):
            return champion, {}

    forced = 0
    for k in range(60):
        h = run_rsl(Null(), 1, RunStore(tmp_path, "toy", f"null{k}"), seed=k, log=lambda _: None,
                    gate_pairs=200)
        forced += h[1]["promoted"]
    assert forced <= 8                     # default: no forced promotion (old default: ~50 %)
    # opt-in forced first promotion still requires lcb > -first_margin
    h = run_rsl(ToyPlugin(step=0.05), 1, RunStore(tmp_path, "toy", "nim"), seed=3,
                log=lambda _: None, gate_pairs=200, always_promote_first=True, first_margin=0.5)
    g = h[1]["metrics"]["gate"]
    assert h[1]["promoted"] == (g["promote"] or (g["mean"] > 0 and g["lcb"] > -0.5))
    h = run_rsl(ToyPlugin(step=-1.0), 1, RunStore(tmp_path, "toy", "worse"), seed=0,
                log=lambda _: None, gate_pairs=200, always_promote_first=True, first_margin=0.5)
    assert not h[1]["promoted"]


def test_run_rsl_sequential_rounds(tmp_path):
    p = ToyPlugin(step=0.12)
    hist = run_rsl(p, 4, RunStore(tmp_path, "toy", "seq"), seed=0, log=lambda _: None,
                   gate_pairs=50, max_rounds=3)
    for h in hist[1:]:
        g = h["metrics"]["gate"]
        assert 1 <= g["rounds"] <= 3 and g["n"] == 50 * g["rounds"]
        assert g["alpha"] == pytest.approx(0.05 / 3) and g["alpha_total"] == 0.05
    assert any(h["metrics"]["gate"]["rounds"] > 1 for h in hist[1:])
    seen = [s for block in p.eval_seeds for s in block]
    assert len(seen) == len(set(seen))     # every round uses fresh gate seeds


def test_run_rsl_legacy_plugin_and_final_check(tmp_path):
    hist = run_rsl(LegacyPlugin(), 2, RunStore(tmp_path, "toy", "legacy"), log=lambda _: None)
    assert hist[1]["metrics"]["gate"]["n"] == 100
    with pytest.raises(TypeError):
        run_rsl(LegacyPlugin(), 2, RunStore(tmp_path, "toy", "legacy2"), gate_pairs=10,
                log=lambda _: None)
    s = RunStore(tmp_path, "toy", "fc")
    run_rsl(ToyPlugin(step=1.0), 3, s, log=lambda _: None, gate_pairs=100)
    p = ToyPlugin()
    out = final_check(p, s, n_pairs=200, n_boot=500)
    assert out["n_gates"] == 3 and out["expected_false_promotions_max"] == pytest.approx(0.15)
    assert p.eval_seeds == [heldout_seeds(200)] and out["gate"]["promote"]
    assert s.read_json("final_check")["champion"] == s.registry["champion"]
