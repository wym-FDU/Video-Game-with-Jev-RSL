"""Diagnosis of the first Backgammon RSL run (runs/backgammon/main).

In that run every generation after gen 1 was rejected by the paired gate and
was significantly worse than gen 1. This script reproduces the diagnosis:
continue TD(lambda) self-play from gen 1 under three settings and measure each
continuation against the hand-written heuristic on held-out dice.

    league-0.01     league_frac 0.1 against gen 0 (as in the run), alpha 0.01
    noleague-0.01   no league, alpha 0.01
    noleague-0.003  no league, alpha 0.003

    python -m jev_arena.experiments.bg_diagnosis [--quick] [--games N] [--eval N]
"""
from __future__ import annotations

import argparse
import time

from . import common as C
from ..engines.heuristic_backgammon import BackgammonHeuristic
from ..engines.jev_backgammon import JevBackgammon
from ..rsl.backgammon_rsl import BackgammonRSLPlugin, match_stats, train_selfplay
from ..rsl.store import RunStore

SETTINGS = (("league-0.01", True, 0.01), ("noleague-0.01", False, 0.01), ("noleague-0.003", False, 0.003))
TRAIN_SEED = 1_234_567_890          # inside the plugins' training range [1e9, 2^31)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--run", default="main")
    ap.add_argument("--games", type=int, default=None, help="continuation self-play games (default 4000)")
    ap.add_argument("--eval", type=int, default=None, help="games vs heuristic (even; default 600)")
    a = ap.parse_args(argv)
    n_train = a.games or (400 if a.quick else 4000)
    n_eval = a.eval or (60 if a.quick else 600)
    seed0 = C.eval_seeds("backgammon", 1, offset=100_000)[0]
    machine_start = C.machine_info()

    store = RunStore(C.RUNS, "backgammon", a.run)
    plugin = BackgammonRSLPlugin(log=lambda *_: None)
    g0 = plugin.load_payload(store.load_generation(0))
    g1 = plugin.load_payload(store.load_generation(1))

    def evaluate(model) -> dict:
        s = match_stats(JevBackgammon(model), BackgammonHeuristic(), n_eval, seed0=seed0)
        return {"win_rate": s["win_rate"], "wr_ci": list(s["wr_ci"]), "ppg": s["ppg"], "n": n_eval}

    t = time.time()
    rows = [{"setting": "gen1 (no further training)", "league": False, "alpha": None, **evaluate(g1)}]
    print(f"gen1: {rows[0]['win_rate']:.3f} {rows[0]['wr_ci']}")
    for name, league, alpha in SETTINGS:
        m = g1.copy()
        stats = train_selfplay(m, n_train, seed=TRAIN_SEED, alpha=alpha, lam=0.7, epsilon=0.01,
                               league=(g0,) if league else (), league_frac=0.1 if league else 0.0)
        r = {"setting": name, "league": league, "alpha": alpha, "train_games": n_train,
             "league_games": stats["league_games"], **evaluate(m)}
        rows.append(r)
        print(f"{name}: {r['win_rate']:.3f} {r['wr_ci']} ppg {r['ppg']:+.3f} ({time.time() - t:.0f}s)")
    payload = {"run": a.run, "eval_seed0": seed0, "train_seed": TRAIN_SEED, "rows": rows,
               "protocol": "continue TD(0.7) self-play from gen 1; Jev (T=0.05) vs BackgammonHeuristic, "
                           "dice-matched pairs with colours swapped; Wilson 95% CI"}
    path = C.write_results("bg_diagnosis", payload, a.quick, machine_start=machine_start)
    print(f"wrote {path}")
    return payload


if __name__ == "__main__":
    main()
