"""Generic RSL generation loop: improve champion -> paired gate -> promote, with a run store.

Game-specific work (self-play, System-Two relabelling, training, evaluation)
lives in an ``RSLPlugin``. ``improve`` is always applied to the *current
champion*; rejected candidates are discarded (plugins may keep accumulated
data, e.g. DAgger datasets, in their own state - not persisted on resume).
Per-generation RNG = ``default_rng([seed, gen])`` so resumed runs reproduce.

Seed plan (disjoint ranges; plugins should use them):
  held-out benchmark  ``heldout_seeds(n)``     = 0 .. n-1        (never gated on)
  gate, generation g  ``gate_seeds(g, n)``     = 10^6 + 10^4 g + i (i < 10^4)
  training            ``train_seeds(rng, n)``  in [10^9, 2^31)
If ``gate_pairs`` is set and the plugin's ``paired_eval`` accepts ``seeds``,
the loop passes ``gate_seeds`` itself; with ``max_rounds > 1`` an inconclusive
gate (mean > 0, not promoted) asks for another block of seeds, each look at
``alpha / max_rounds`` (Bonferroni, so the overall level stays <= alpha).

Resume: the run config is stored in ``rsl_config.json`` and a mismatch
raises ``ValueError``; JSONL records of a crashed (unregistered) generation
(tagged with ``gen`` via ``store.gen``) are dropped before it is retried.
Every gate is a level-alpha test, so over G generations expect up to
``G * alpha`` false promotions: check the final champion against gen 0 on
held-out seeds with ``final_check``.
"""
from __future__ import annotations

import inspect
import time
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from .gate import paired_test
from .store import RunStore

GATE_BASE, GATE_STRIDE, TRAIN_LO, TRAIN_HI = 10 ** 6, 10 ** 4, 10 ** 9, 2 ** 31


def heldout_seeds(n: int) -> list[int]:
    return list(range(n))


def gate_seeds(gen: int, n: int, start: int = 0) -> list[int]:
    if start + n > GATE_STRIDE:
        raise ValueError(f"at most {GATE_STRIDE} gate seeds per generation")
    return [GATE_BASE + GATE_STRIDE * gen + i for i in range(start, start + n)]


def train_seeds(rng: np.random.Generator, n: int) -> list[int]:
    return [int(x) for x in rng.integers(TRAIN_LO, TRAIN_HI, size=n)]


class RSLPlugin(Protocol):
    game: str

    def init_model(self, seed: int) -> Any: ...
    def improve(self, champion: Any, gen: int, rng: np.random.Generator,
                store: RunStore) -> tuple[Any, dict]: ...
    # may also accept ``seeds: Sequence[int]`` (keyword) -> loop-controlled gate seeds
    def paired_eval(self, candidate: Any, champion: Any, gen: int) -> list[float]: ...
    def benchmark(self, model: Any, gen: int) -> dict: ...
    def save_payload(self, model: Any) -> Any: ...
    def load_payload(self, payload: Any) -> Any: ...


def _accepts_seeds(fn: Callable) -> bool:
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "seeds" in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())


def _gate(plugin: RSLPlugin, cand: Any, champion: Any, g: int, *, alpha: float, n_boot: int,
          seed: int, min_effect: float, rule: str, gate_pairs: int | None,
          max_rounds: int) -> dict:
    if gate_pairs is None:
        diffs = list(plugin.paired_eval(cand, champion, g))
        return paired_test(diffs, alpha=alpha, n_boot=n_boot, seed=seed, min_effect=min_effect,
                           rule=rule) | {"rounds": 1}
    diffs: list[float] = []
    a = alpha / max(1, max_rounds)
    for r in range(max(1, max_rounds)):
        diffs += list(plugin.paired_eval(cand, champion, g,
                                         seeds=gate_seeds(g, gate_pairs, r * gate_pairs)))
        gate = paired_test(diffs, alpha=a, n_boot=n_boot, seed=seed, min_effect=min_effect,
                           rule=rule)
        if gate["promote"] or gate["n"] == 0 or gate["mean"] <= 0:
            break
    return gate | {"rounds": r + 1, "alpha_total": alpha}


def run_rsl(plugin: RSLPlugin, generations: int, store: RunStore, seed: int = 0,
            alpha: float = 0.05, min_effect: float = 0.0, log: Callable[[str], None] = print,
            always_promote_first: bool = False, n_boot: int = 5000, *,
            first_margin: float = 0.0, gate_rule: str = "boot", gate_pairs: int | None = None,
            max_rounds: int = 1, config: dict | None = None) -> list[dict]:
    """Run until generation ``generations`` exists; returns the full registry history.

    ``always_promote_first``: gen 1 is promoted without significance if it is
    non-inferior (gate ``lcb > -first_margin`` and mean > 0), e.g. to replace a
    random init. ``config`` (plugin hyper-parameters) is stored and checked on resume.
    """
    if gate_pairs is not None and not _accepts_seeds(plugin.paired_eval):
        raise TypeError("gate_pairs requires plugin.paired_eval(..., seeds=...)")
    cfg = {"game": plugin.game, "seed": seed, "alpha": alpha, "min_effect": min_effect,
           "n_boot": n_boot, "always_promote_first": always_promote_first,
           "first_margin": first_margin, "gate_rule": gate_rule, "gate_pairs": gate_pairs,
           "max_rounds": max_rounds, "plugin": config or {}}
    last = store.last_gen()
    cfg_path = store.dir / "rsl_config.json"
    if last is not None and cfg_path.exists():
        old = store.read_json("rsl_config")
        diff = {k: (old.get(k), v) for k, v in store_roundtrip(cfg).items() if old.get(k) != v}
        if diff:
            raise ValueError(f"resume of {store.dir} with a different config (old, new): {diff}")
    else:
        if last is not None:
            log(f"[rsl:{plugin.game}] warning: {store.dir} has no rsl_config.json; recording current")
        store.write_json("rsl_config", cfg)
    dropped = store.drop_records_after(-1 if last is None else last)
    if dropped:
        log(f"[rsl:{plugin.game}] dropped {dropped} JSONL records of unregistered generations")

    if last is None:
        store.gen = 0
        t = time.perf_counter()
        model = plugin.init_model(seed)
        t_init = time.perf_counter() - t
        t = time.perf_counter()
        bench = plugin.benchmark(model, 0)
        t_bench = time.perf_counter() - t
        metrics = {"train": {}, "gate": None, "bench": bench, "promoted": True,
                   "time_s": {"improve": t_init, "eval": 0.0, "bench": t_bench}}
        store.save_generation(0, plugin.save_payload(model), metrics, parent=None, promoted=True,
                              notes="init")
        log(f"[rsl:{plugin.game}] gen 0 init bench={_fmt(bench)}")
        last, champ_gen, champion = 0, 0, model
    else:
        ch = store.champion()
        if ch is None:
            raise RuntimeError(f"run {store.dir} has generations but no champion")
        champ_gen, champion = ch[0], plugin.load_payload(ch[1])
        log(f"[rsl:{plugin.game}] resume after gen {last}, champion = gen {champ_gen}")

    for g in range(last + 1, generations + 1):
        store.gen = g
        rng = np.random.default_rng([seed, g])
        t = time.perf_counter()
        cand, stats = plugin.improve(champion, g, rng, store)
        t_imp = time.perf_counter() - t
        t = time.perf_counter()
        gate = _gate(plugin, cand, champion, g, alpha=alpha, n_boot=n_boot, seed=seed * 1000 + g,
                     min_effect=min_effect, rule=gate_rule, gate_pairs=gate_pairs,
                     max_rounds=max_rounds)
        t_eval = time.perf_counter() - t
        forced = (always_promote_first and g == 1 and not gate["promote"] and gate["n"] > 1
                  and gate["mean"] > 0 and gate["lcb"] > -first_margin)
        promote = bool(gate["promote"] or forced)
        gate["forced_first"] = bool(forced)
        t = time.perf_counter()
        bench = plugin.benchmark(cand, g)
        t_bench = time.perf_counter() - t
        metrics = {"train": stats, "gate": gate, "bench": bench, "promoted": promote,
                   "champion_before": champ_gen,
                   "time_s": {"improve": t_imp, "eval": t_eval, "bench": t_bench}}
        store.save_generation(g, plugin.save_payload(cand), metrics, parent=champ_gen,
                              promoted=promote)
        log(f"[rsl:{plugin.game}] gen {g} (parent {champ_gen}) {_fmt_gate(gate)} "
            f"{'PROMOTED' if promote else 'rejected'} bench={_fmt(bench)} "
            f"t={t_imp:.1f}/{t_eval:.1f}/{t_bench:.1f}s")
        if promote:
            champ_gen, champion = g, cand
    store.gen = None
    return store.history()


def store_roundtrip(obj: Any) -> Any:
    """``obj`` as it reads back from the store's strict JSON (for config comparison)."""
    import json
    from .store import dumps
    return json.loads(dumps(obj))


def final_check(plugin: RSLPlugin, store: RunStore, n_pairs: int, alpha: float = 0.05,
                n_boot: int = 5000, rule: str = "boot") -> dict:
    """Champion vs gen 0 on held-out seeds (needs ``paired_eval(..., seeds=...)``).

    Written to ``final_check.json``; also reports how many gates were run and the
    expected number of false promotions under the null (``n_gates * alpha``).
    """
    champ, base = store.registry["champion"], 0
    gens = [e for e in store.history() if e["gen"] > 0]
    out: dict[str, Any] = {"champion": champ, "baseline": base, "n_gates": len(gens),
                           "n_promoted": sum(e["promoted"] for e in gens),
                           "expected_false_promotions_max": len(gens) * alpha}
    if champ is not None and champ != base:
        cm = plugin.load_payload(store.load_generation(champ))
        bm = plugin.load_payload(store.load_generation(base))
        diffs = plugin.paired_eval(cm, bm, -1, seeds=heldout_seeds(n_pairs))
        out["gate"] = paired_test(diffs, alpha=alpha, n_boot=n_boot, seed=999_983, rule=rule)
    store.write_json("final_check", out)
    return out


def _fmt_gate(g: dict) -> str:
    if not g.get("n") or g.get("mean") is None:
        return f"n={g.get('n', 0)} (no pairs)"
    return (f"mean={g['mean']:+.4g} lcb={g['lcb']:+.3g} ci=[{g['ci_low']:+.3g},{g['ci_high']:+.3g}] "
            f"p_sign={g['p_sign']:.3g} W/L/T={g['wins']}/{g['losses']}/{g['ties']}"
            + (f" rounds={g['rounds']}" if g.get("rounds", 1) > 1 else ""))


def _fmt(d: dict) -> str:
    return " ".join(f"{k}={v:.4g}" if isinstance(v, (int, float)) else f"{k}={v}"
                    for k, v in d.items() if not isinstance(v, (dict, list)))


def _main() -> None:
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(description="Show an RSL run registry (runs/<game>/<run_id>).")
    ap.add_argument("run_dir", type=Path)
    a = ap.parse_args()
    reg = json.loads((a.run_dir / "registry.json").read_text())
    print(f"{reg['game']} / {reg['run_id']}  champion = gen {reg['champion']}")
    for e in reg["generations"]:
        g = e["metrics"].get("gate")
        gate = _fmt_gate(g) if g else "-"
        print(f"gen {e['gen']:3d} parent={e['parent']!s:>4} {'P' if e['promoted'] else '.'} "
              f"{gate}  bench: {_fmt(e['metrics'].get('bench', {}))}")


if __name__ == "__main__":
    _main()
