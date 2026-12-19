"""E8: Official TypeSafe Jev (jev-1.16.0) control group via RemoteSystemOne.

Evaluates the live proprietary TypeSafe Jev 1.16.0 model over an OpenRouter/TypeSafe-
compatible ``/v1/systemone`` endpoint (never modifying E1-E7 result files) and compares
it head-to-head with the local RSL-trained Jev champions and local Qwen2.5 LLMs.

Sub-benchmarks (hard-capped by ``--max-calls``):
  A. E7-matched interface, latency & calibration benchmark (100 Tetris + 100 Backgammon
     states from ``e7_interface`` sampling, asking all three typed primitives in one call).
  B. Live real-time Tetris control (Clean L0/L19 and GarbageBench L0/L9, 3 seeds each,
     ``max_pieces=60``) replaying actual live HTTP wall-clock latency per decision.
  C. Live Backgammon match control (dice-matched, swapped colors, untimed to measure pure
     move strength while recording per-move live latency to compute implied 250 ms / 1 s
     blitz forfeit rates): official Jev vs local Jev, and official Jev vs heuristic.

Usage (from ``jev-arena/``)::

    ../.venv/bin/python -m jev_arena.experiments.e8_official_jev \
        --url https://4zapi.com/v1/systemone \
        --key-file /path/to/api_key \
        --model jev-1.16.0 \
        --max-calls 1200
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..engines.prompts import BACKGAMMON_RULES, TETRIS_RULES, _piece_shape
from ..engines.remote_systemone import RemoteSystemOne
from ..games.backgammon import BackgammonSession, make_questions as bg_questions
from ..games.tetris import TetrisSession, tetris_questions
from ..jev import Choice, DecisionResult, Question
from ..rsl.tetris_rsl import GarbageBench, GarbageSession
from . import common as C
from . import e7_interface as e7
from .e1_latency import sample_states

NAME = "e8_official_jev"
PRICE_PER_M_INPUT = 0.042   # TypeSafe official published rate ($/1M input tokens; output $0)


# ------------------------------------------------------------------ compact state formatters

def format_tetris_state(obs: Mapping[str, Any]) -> str:
    """Compact ASCII Tetris position matching prompts.py info without duplicating options."""
    piece = obs["current"]
    opts = obs.get("options") or []
    rots = sorted({int(o["id"][1:o["id"].index("x")]) for o in opts})
    shapes: list[str] = []
    for r in rots:
        shapes.append(f"rot {r}: " + " / ".join(_piece_shape(piece, r)))
    hidden = [h for h in obs.get("hidden", []) if "#" in h]
    lines = [
        TETRIS_RULES,
        "Board (top row 20 down to bottom row 1; cols 0-9):",
        "   0123456789",
    ] + [f"{20 - i:>2} {row}" for i, row in enumerate(obs["board"])]
    if hidden:
        lines.append(f"Hidden spawn rows occupied: {len(hidden)}")
    lines += [
        f"Heights: {' '.join(map(str, obs['heights']))}",
        f"Current: {piece} | Preview: {obs['preview']} | Level: {obs.get('level', 0)} | Lines: {obs.get('lines', 0)}",
        "Piece shapes (leftmost col = col of leftmost '#'): " + "; ".join(shapes),
    ]
    return "\n".join(lines)


def format_bg_state(obs: Mapping[str, Any]) -> str:
    """Compact ASCII Backgammon position matching prompts.py info without duplicating options."""
    d = obs["dice"]
    return "\n".join([
        BACKGAMMON_RULES,
        obs["ascii"],
        f"Dice: {d[0]}, {d[1]}" + (" (doubles: 4 moves)" if d[0] == d[1] else ""),
        f"Pip count: X(you)={obs['pip_mover']}, O(opp)={obs['pip_opp']} | "
        f"Bar: X={obs['bar_mover']}, O={obs['bar_opp']} | Off: X={obs['off_mover']}, O={obs['off_opp']}",
    ])


def shuffle_action_question(qs: Mapping[str, Question], seed: int) -> tuple[dict[str, Question], list[str]]:
    """Deterministically shuffle Choice options to eliminate heuristic ordering bias."""
    out = dict(qs)
    order: list[str] = []
    q = out.get("action")
    if isinstance(q, Choice):
        items = list(q.options.items())
        random.Random(seed).shuffle(items)
        out["action"] = Choice(q.instructions, dict(items))
        order = [k for k, _ in items]
    return out, order


# ------------------------------------------------------------------ budget-tracked remote client

class BudgetedRemote:
    def __init__(self, url: str, key_file: str, model: str, game: str,
                 max_calls: int, timeout_s: float = 25.0, retries: int = 3):
        fmt = format_tetris_state if game == "tetris" else format_bg_state
        self.engine = RemoteSystemOne(
            url=url,
            api_key_file=key_file,
            model=model,
            timeout_s=timeout_s,
            name=f"official-{model}",
            use_proxy=True,
            state_formatter=fmt,
            noul_field="instructions",
            score_criteria=True,
        )
        self.max_calls = max_calls
        self.retries = retries
        self.calls = 0
        self.errors = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.latencies_ms: list[float] = []

    def remaining(self) -> int:
        return max(0, self.max_calls - self.calls)

    def decide(self, state: dict, qs: Mapping[str, Question], *,
               counter_ref: dict[str, int] | None = None) -> DecisionResult:
        last_res: DecisionResult | None = None
        for attempt in range(self.retries):
            if counter_ref is not None:
                counter_ref["calls"] += 1
            self.calls += 1
            res = self.engine.decide(state, qs)
            last_res = res
            usage = res.meta.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            err = res.meta.get("error")
            if err is None:
                self.latencies_ms.append(res.latency_ms)
                return res
            self.errors += 1
            # Retry only transient network/429/5xx errors
            transient = (
                "timeout" in str(err).lower()
                or "network" in str(err).lower()
                or "http 429" in str(err)
                or "http 5" in str(err)
            )
            if not transient or attempt == self.retries - 1:
                break
            time.sleep(0.8 * (2 ** attempt))
        assert last_res is not None
        self.latencies_ms.append(last_res.latency_ms)
        return last_res

    def stats(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "est_usd_official_rate": self.input_tokens / 1e6 * PRICE_PER_M_INPUT,
            "latency_ms": C.lat_summary(self.latencies_ms) if self.latencies_ms else {},
        }


# ------------------------------------------------------------------ Part A: E7-matched benchmark

def run_part_a(url: str, key_file: str, model: str, n_states: int, shared_calls: dict[str, int],
               max_calls: int, run_tetris: str, run_bg: str, seed: int = 0) -> tuple[dict[str, Any], dict[str, BudgetedRemote]]:
    out: dict[str, Any] = {"n_per_game": n_states, "games": {}}
    clients: dict[str, BudgetedRemote] = {}
    for g in ("tetris", "backgammon"):
        states = sample_states(g, n_states, C.eval_seeds(g, 2000, offset=e7.SEED_OFFSET), **e7.SAMPLING[g])
        ref_names = e7.REFS[g]
        run_id = run_tetris if g == "tetris" else run_bg
        ref_choices = {}
        for rn in ref_names:
            eng = C.make_engine(g, rn, run=run_id, seed=seed)
            ref_choices[rn] = [eng.decide(*s.request(None, heads=False)).choice("action") for s in states]
        r1, r2 = ref_choices[ref_names[0]], ref_choices[ref_names[1]]

        # Local Jev on exact same states
        local_eng = C.make_engine(g, "jev", run=run_id, seed=seed)
        local_rows = e7.evaluate(local_eng, states, r1, r2, max_seconds=None, order_seed=seed)
        local_sum = e7.summarize(local_rows)

        # Official Jev (all 3 typed primitives in one HTTP call)
        client = BudgetedRemote(url, key_file, model, g, max_calls=max_calls)
        clients[g] = client
        rows: list[dict[str, Any]] = []
        noul_key = "danger" if g == "tetris" else "win"
        score_key = "health" if g == "tetris" else "outcome"
        t_start = time.perf_counter()
        for i, s in enumerate(states):
            if shared_calls["calls"] >= max_calls:
                break
            obs, qs_orig = s.request(None, heads=True)
            qs, order = shuffle_action_question(qs_orig, seed=seed * 10000 + i)
            res = client.decide(obs, qs, counter_ref=shared_calls)
            m = res.meta or {}
            ans = res.answers["action"]
            ok = bool(ans.choice is not None and ans.choice in qs["action"].options)
            pos = order.index(ans.choice) if ok and ans.choice in order else None
            rows.append({
                "state": i,
                "game_seed": s.seed,
                "kind": s.kind,
                "status": "ok" if ok else ("http_error" if m.get("error") else "invalid"),
                "parse_ok": bool(m.get("parse_ok")),
                "error": m.get("error"),
                "choice": ans.choice if ok else None,
                "n_options": len(order),
                "agree": bool(ok and ans.choice == r1[i]),
                "agree2": bool(ok and ans.choice == r2[i]),
                "p_ref": float(ans.probabilities.get(r1[i], 0.0)) if r1[i] is not None else 0.0,
                "confidence": float(ans.confidence),
                "shown_position": pos,
                "wall_ms": float(res.latency_ms),
                "noul_val": float(res.answers[noul_key].noul) if noul_key in res.answers else None,
                "score_val": float(res.answers[score_key].score) if score_key in res.answers else None,
                "n_opts_shown": len(order),
                "input_tokens": int((m.get("usage") or {}).get("input_tokens") or 0),
                "output_tokens": int((m.get("usage") or {}).get("output_tokens") or 0),
            })
            if (i + 1) % 25 == 0 or i + 1 == len(states):
                print(f"[Part A | {g}] {i + 1}/{len(states)} | agree={np.mean([r['agree'] for r in rows]):.3f} | "
                      f"valid={np.mean([r['status']=='ok' for r in rows]):.3f} | "
                      f"med={statistics.median([r['wall_ms'] for r in rows]):.0f} ms | "
                      f"total_calls={shared_calls['calls']}", flush=True)

        n = len(rows)
        ok_n = sum(r["status"] == "ok" for r in rows)
        ag_n = sum(r["agree"] for r in rows)
        ag2_n = sum(r["agree2"] for r in rows)
        fp_n = sum(r["shown_position"] == 0 for r in rows if r["status"] == "ok")
        ag_vals = [float(r["agree"]) for r in rows]
        clusters = [r["game_seed"] for r in rows]
        c_lo, c_hi = e7.cluster_ci(ag_vals, clusters)
        w_lo, w_hi = e7.wilson(ag_n, n)
        w2_lo, w2_hi = e7.wilson(ag2_n, n)
        lats = [r["wall_ms"] for r in rows]
        ch_mean = float(np.mean([1.0 / r["n_options"] for r in rows])) if rows else 0.0

        # Paired vs local Jev on identical states
        l_by_state = {r["state"]: r for r in local_rows}
        diffs = [float(r["agree"]) - float(l_by_state[r["state"]]["agree"]) for r in rows if r["state"] in l_by_state]
        d_cls = [r["game_seed"] for r in rows if r["state"] in l_by_state]
        dc_lo, dc_hi = e7.cluster_ci(diffs, d_cls)

        summary = {
            "n": n,
            "n_games": len(set(clusters)),
            "valid_rate": ok_n / n if n else 0.0,
            "parse_ok_all_heads_rate": sum(r["parse_ok"] for r in rows) / n if n else 0.0,
            "error_rate": sum(r["error"] is not None for r in rows) / n if n else 0.0,
            "agree": ag_n / n if n else 0.0,
            "agree_ci95_wilson": [w_lo, w_hi],
            "agree_ci95_cluster": [c_lo, c_hi],
            "agree_secondary": ag2_n / n if n else 0.0,
            "agree_secondary_ci95_wilson": [w2_lo, w2_hi],
            "chance": ch_mean,
            "first_position_rate": fp_n / ok_n if ok_n else 0.0,
            "mean_confidence": float(np.mean([r["confidence"] for r in rows])) if rows else 0.0,
            "p_ref_mean": float(np.mean([r["p_ref"] for r in rows])) if rows else 0.0,
            "latency_wall_ms": C.lat_summary(lats) if lats else {},
            "elapsed_s": time.perf_counter() - t_start,
            "input_tokens": sum(r["input_tokens"] for r in rows),
            "output_tokens": sum(r["output_tokens"] for r in rows),
            "paired_vs_local_jev": {
                "n": len(diffs),
                "official_agree": ag_n / n if n else 0.0,
                "local_jev_agree": float(np.mean([float(l_by_state[r["state"]]["agree"]) for r in rows])) if rows else 0.0,
                "diff": float(np.mean(diffs)) if diffs else 0.0,
                "diff_ci95_cluster": [dc_lo, dc_hi],
            },
            "local_jev_summary": {
                "agree": local_sum["agree"],
                "agree_ci95_wilson": local_sum["agree_ci95_wilson"],
                "agree_ci95_cluster": local_sum["agree_ci95"],
                "agree_secondary": local_sum["agree_secondary"],
                "mean_confidence": local_sum["mean_confidence"],
                "latency_wall_ms": local_sum["latency"],
            },
        }
        out["games"][g] = {
            "references": list(ref_names),
            "reference_agreement": float(np.mean([a == b for a, b in zip(r1, r2)])),
            "official_summary": summary,
            "rows": rows,
        }
    return out, clients


# ------------------------------------------------------------------ Part B: Full E2-aligned Tetris suite

def run_part_b(client: BudgetedRemote, shared_calls: dict[str, int], max_calls: int,
               seeds: Sequence[int], trace_lats_ms: Sequence[float],
               max_pieces: int = 150) -> dict[str, Any]:
    plan = (
        [("clean", lv) for lv in (0, 5, 9, 13, 16, 19, 29)]
        + [("garbage", lv) for lv in (0, 9, 19, 29)]
    )
    min_lat = float(min(trace_lats_ms)) if trace_lats_ms else 840.0
    cells: list[dict[str, Any]] = []
    for variant, level in plan:
        eps: list[dict[str, Any]] = []
        for sd in seeds:
            if shared_calls["calls"] >= max_calls:
                break
            if variant == "clean":
                sess = TetrisSession(seed=sd, level=level, realtime=True, max_pieces=max_pieces)
            else:
                sess = GarbageSession(seed=sd, bench=GarbageBench(max_pieces=max_pieces),
                                      level=level, realtime=True)
            reasons: Counter[str] = Counter()
            lats: list[float] = []
            live_calls = 0
            skipped_locks = 0
            rng = random.Random(f"e8b-{variant}-{level}-{sd}")
            while not sess.done and shared_calls["calls"] < max_calls:
                obs = sess.observation()
                ttl = float(obs.get("time_to_lock_ms", 1e9))
                # Exact skip: if time_to_lock < minimum observed cloud RTT, piece locks before any reply
                if trace_lats_ms and ttl < min_lat:
                    sampled = float(rng.choice(trace_lats_ms))
                    info = sess.step(None, sampled)
                    reasons[str(info.info.get("reason", "locked_before_answer"))] += 1
                    lats.append(sampled)
                    skipped_locks += 1
                else:
                    qs, _ = shuffle_action_question(tetris_questions(obs), seed=sd * 1000 + sess.pieces)
                    res = client.decide(obs, {"action": qs["action"]}, counter_ref=shared_calls)
                    opt_id = res.answers["action"].choice
                    info = sess.step(opt_id, res.latency_ms)
                    reasons[str(info.info.get("reason", "unknown"))] += 1
                    lats.append(float(res.latency_ms))
                    live_calls += 1
            tot = max(1, sum(reasons.values()))
            eps.append({
                "seed": sd,
                "lines": int(sess.lines),
                "pieces": int(sess.pieces),
                "topped_out": bool(sess.topped_out),
                "executed_frac": reasons["executed"] / tot,
                "locked_frac": (reasons["locked_before_answer"] + reasons["locked_during_answer"] + reasons["locked_during_move"] + reasons["locked_during_input"]) / tot,
                "path_blocked_frac": reasons["path_blocked"] / tot,
                "reasons": dict(reasons),
                "n_live_calls": live_calls,
                "n_skipped_locks": skipped_locks,
                "median_latency_ms": float(statistics.median(lats)) if lats else 0.0,
            })
        if eps:
            ln_vals = [float(e["lines"]) for e in eps]
            mean_ln = float(np.mean(ln_vals))
            if len(ln_vals) >= 2:
                sd_ln = float(np.std(ln_vals, ddof=1))
                t95 = 4.303 if len(ln_vals) == 3 else (12.706 if len(ln_vals) == 2 else 2.262)
                half = t95 * sd_ln / (len(ln_vals) ** 0.5)
                ci95 = [mean_ln - half, mean_ln + half]
            else:
                ci95 = [mean_ln, mean_ln]
            cell = {
                "variant": variant,
                "level": level,
                "n": len(eps),
                "max_pieces": max_pieces,
                "lines_mean": mean_ln,
                "lines_ci95": ci95,
                "pieces_mean": float(np.mean([e["pieces"] for e in eps])),
                "topout_frac": float(np.mean([e["topped_out"] for e in eps])),
                "executed_frac": float(np.mean([e["executed_frac"] for e in eps])),
                "locked_frac": float(np.mean([e["locked_frac"] for e in eps])),
                "path_blocked_frac": float(np.mean([e["path_blocked_frac"] for e in eps])),
                "n_live_calls": sum(e["n_live_calls"] for e in eps),
                "n_skipped_locks": sum(e["n_skipped_locks"] for e in eps),
                "median_latency_ms": float(np.mean([e["median_latency_ms"] for e in eps])),
                "episodes": eps,
            }
            cells.append(cell)
            print(f"[Part B | Tetris {variant} L{level}] n={cell['n']} lines={cell['lines_mean']:.1f} "
                  f"pieces={cell['pieces_mean']:.1f} exec={cell['executed_frac']:.1%} "
                  f"lock={cell['locked_frac']:.1%} live={cell['n_live_calls']} skip={cell['n_skipped_locks']} "
                  f"med={cell['median_latency_ms']:.0f} ms calls={shared_calls['calls']}", flush=True)
    return {"seeds": list(seeds), "max_pieces": max_pieces, "cells": cells}


# ------------------------------------------------------------------ Part C: Full E6-aligned Backgammon blitz suite

def run_part_c(client: BudgetedRemote, shared_calls: dict[str, int], max_calls: int,
               run_bg: str, trace_lats_ms: Sequence[float],
               n_pairs: int = 5, out_path: Path | None = None,
               payload_ref: dict[str, Any] | None = None) -> dict[str, Any]:
    local_jev = C.make_engine("backgammon", "jev", run=run_bg, seed=0)
    heuristic = C.make_engine("backgammon", "heuristic", seed=0)
    e6_seed0 = C.eval_seeds("backgammon", 1)[0]
    clocks: list[float | None] = [10.0, 25.0, 100.0, 250.0, 1000.0, None]
    matchups = [
        ("official-jev vs local-jev", local_jev),
        ("official-jev vs heuristic", heuristic),
    ]
    out: dict[str, Any] = {}
    for label, opp in matchups:
        by_clock: dict[str, Any] = {}
        for clk in clocks:
            ck = "inf" if clk is None else f"{int(clk)}ms"
            games: list[dict[str, Any]] = []
            off_lats: list[float] = []
            live_calls_total = 0
            skipped_forfeits_total = 0
            forfeits = 0
            off_moves = 0
            budget_exhausted = False
            for p_idx in range(n_pairs):
                dseed = e6_seed0 + p_idx
                for swap in (0, 1):
                    if clk is None and shared_calls["calls"] >= max_calls:
                        budget_exhausted = True
                        break
                    sess = BackgammonSession(seed=dseed, move_time_ms=clk, max_turns=220, dice_seed=dseed)
                    off_side = swap
                    plies = 0
                    g_lats: list[float] = []
                    g_live = 0
                    g_skip = 0
                    g_forf = 0
                    g_moves = 0
                    rng = random.Random(f"e8c-{label}-{ck}-{dseed}-{swap}")
                    while not sess.done:
                        if sess.to_move == off_side:
                            obs = sess.observation()
                            qs_all = bg_questions(sess.legal_options())
                            opts = qs_all["action"].options
                            if len(opts) <= 1:
                                opt_id = next(iter(opts)) if opts else None
                                sess.step(opt_id, 0.0)
                            else:
                                g_moves += 1
                                off_moves += 1
                                if clk is not None and trace_lats_ms:
                                    sampled = float(rng.choice(trace_lats_ms))
                                    if sampled > clk:
                                        # Exact E6 skip: answer exceeds clock -> deterministic fallback
                                        g_skip += 1
                                        skipped_forfeits_total += 1
                                        g_forf += 1
                                        forfeits += 1
                                        g_lats.append(sampled)
                                        off_lats.append(sampled)
                                        sess.step(None, sampled)
                                        plies += 1
                                        continue
                                if shared_calls["calls"] >= max_calls:
                                    budget_exhausted = True
                                    break
                                qs, _ = shuffle_action_question({"action": qs_all["action"]}, seed=dseed * 1000 + plies)
                                res = client.decide(obs, qs, counter_ref=shared_calls)
                                lat = float(res.latency_ms)
                                opt_id = res.answers["action"].choice
                                if opt_id is None:
                                    opt_id = next(iter(qs["action"].options))
                                g_live += 1
                                live_calls_total += 1
                                g_lats.append(lat)
                                off_lats.append(lat)
                                if clk is not None and lat > clk:
                                    g_forf += 1
                                    forfeits += 1
                                    sess.step(None, lat)
                                else:
                                    sess.step(opt_id, lat)
                        else:
                            obs = sess.observation()
                            qs_all = bg_questions(sess.legal_options())
                            res = opp.decide(obs, {"action": qs_all["action"]})
                            sess.step(res.answers["action"].choice, float(res.latency_ms))
                        plies += 1
                    if budget_exhausted and not sess.done:
                        break
                    score_off = sess.score if off_side == 0 else -sess.score
                    games.append({
                        "pair": p_idx, "swap": swap, "off_side": off_side,
                        "won": score_off > 0, "score_off": int(score_off),
                        "plies": plies, "n_moves": g_moves, "n_forfeits": g_forf,
                        "n_live_calls": g_live, "n_skipped_forfeits": g_skip,
                        "median_latency_ms": float(statistics.median(g_lats)) if g_lats else 0.0,
                    })
                if budget_exhausted:
                    break
            n_g = len(games)
            wins = sum(g["won"] for g in games)
            wlo, whi = e7.wilson(wins, n_g)
            ppg = float(np.mean([g["score_off"] for g in games])) if games else 0.0
            forf_rate = forfeits / off_moves if off_moves else 0.0
            by_clock[ck] = {
                "clock_ms": clk,
                "n_games": n_g,
                "wins_official": wins,
                "win_rate_official": wins / n_g if n_g else 0.0,
                "win_rate_ci95_wilson": [wlo, whi],
                "ppg_official": ppg,
                "forfeit_rate_official": forf_rate,
                "n_official_moves": off_moves,
                "n_live_calls": live_calls_total,
                "n_skipped_forfeits": skipped_forfeits_total,
                "median_latency_ms": float(statistics.median(off_lats)) if off_lats else 0.0,
                "games": games,
            }
            print(f"[Part C | {label} | {ck}] games={n_g} wins={wins} ({wins/n_g if n_g else 0:.1%}) "
                  f"ppg={ppg:+.2f} forf={forf_rate:.1%} live={live_calls_total} skip={skipped_forfeits_total} "
                  f"calls={shared_calls['calls']}", flush=True)
        out[label] = by_clock
        if out_path is not None and payload_ref is not None:
            payload_ref["part_c_backgammon_live"] = out
            out_path.write_text(json.dumps(payload_ref, indent=2), encoding="utf-8")
    return out


# ------------------------------------------------------------------ main

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=os.environ.get("SYSTEMONE_URL", "https://4zapi.com/v1/systemone"))
    ap.add_argument("--key-file", default=os.environ.get("SYSTEMONE_API_KEY_FILE", ""))
    ap.add_argument("--model", default="jev-1.16.0")
    ap.add_argument("--n-states", type=int, default=100, help="Part A states per game (exact E7 match = 100)")
    ap.add_argument("--tetris-seeds", type=int, default=2, help="Part B seeds per cell")
    ap.add_argument("--tetris-max-pieces", type=int, default=60)
    ap.add_argument("--bg-pairs", type=int, default=3, help="Part C dice-matched pairs per matchup (2 games/pair)")
    ap.add_argument("--max-calls", type=int, default=1100)
    ap.add_argument("--resume-part-a", action="store_true", help="Reuse checkpointed Part A from --out")
    ap.add_argument("--run-tetris", default="main-search2")
    ap.add_argument("--run-backgammon", default="main2")
    ap.add_argument("--out", default="results/e8_official_jev.json")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    shared_calls = {"calls": 0}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "experiment": NAME,
        "quick": False,
        "model": args.model,
        "endpoint_host": args.url.split("/")[2] if "://" in args.url else args.url,
        "config": {
            "n_states_per_game": args.n_states,
            "tetris_seeds_per_cell": args.tetris_seeds,
            "tetris_max_pieces": args.tetris_max_pieces,
            "bg_pairs_per_matchup": args.bg_pairs,
            "max_calls": args.max_calls,
            "run_tetris": args.run_tetris,
            "run_backgammon": args.run_backgammon,
        },
        "machine": C.machine_info(),
        "complete": False,
    }

    # Part A (optionally resumed from existing checkpoint)
    clients: dict[str, BudgetedRemote]
    prev = json.loads(out_path.read_text(encoding="utf-8")) if (args.resume_part_a and out_path.exists()) else None
    if prev and prev.get("part_a_interface"):
        print("=== E8 Part A: RESUMED from checkpoint ===", flush=True)
        payload["part_a_interface"] = prev["part_a_interface"]
        clients = {
            g: BudgetedRemote(args.url, args.key_file, args.model, g, max_calls=args.max_calls)
            for g in ("tetris", "backgammon")
        }
        up = prev.get("usage_partial") or {}
        for g, c in clients.items():
            st = up.get(g) or {}
            c.calls = int(st.get("calls") or 0)
            c.errors = int(st.get("errors") or 0)
            c.input_tokens = int(st.get("input_tokens") or 0)
            c.output_tokens = int(st.get("output_tokens") or 0)
            shared_calls["calls"] += c.calls
        print(f"Resumed {shared_calls['calls']} Part A calls.", flush=True)
    else:
        print("=== E8 Part A: E7-matched Interface, Latency & Calibration ===", flush=True)
        part_a, clients = run_part_a(
            args.url, args.key_file, args.model, args.n_states, shared_calls,
            args.max_calls, args.run_tetris, args.run_backgammon, seed=0,
        )
        payload["part_a_interface"] = part_a
        payload["usage_partial"] = {g: c.stats() for g, c in clients.items()}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Extract Part A latency traces for exact skip optimizations in Parts B and C
    t_trace = [float(r["wall_ms"]) for r in (payload["part_a_interface"]["games"].get("tetris", {}).get("rows") or []) if r.get("wall_ms")]
    bg_trace = [float(r["wall_ms"]) for r in (payload["part_a_interface"]["games"].get("backgammon", {}).get("rows") or []) if r.get("wall_ms")]

    # Part B (full E2 levels)
    print("=== E8 Part B: Full E2-aligned Real-Time Tetris Suite ===", flush=True)
    t_seeds = C.eval_seeds("tetris", args.tetris_seeds, offset=0)
    payload["part_b_tetris_live"] = run_part_b(
        clients["tetris"], shared_calls, args.max_calls, t_seeds, t_trace, max_pieces=args.tetris_max_pieces,
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Part C (full E6 clocks)
    print("=== E8 Part C: Full E6-aligned Backgammon Blitz Suite ===", flush=True)
    payload["part_c_backgammon_live"] = run_part_c(
        clients["backgammon"], shared_calls, args.max_calls, args.run_backgammon, bg_trace,
        n_pairs=args.bg_pairs, out_path=out_path, payload_ref=payload,
    )

    total_calls = sum(c.calls for c in clients.values())
    total_errors = sum(c.errors for c in clients.values())
    total_in = sum(c.input_tokens for c in clients.values())
    total_out = sum(c.output_tokens for c in clients.values())
    payload["usage_total"] = {
        "calls": total_calls,
        "errors": total_errors,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "est_usd_official_rate": total_in / 1e6 * PRICE_PER_M_INPUT,
        "by_game": {g: c.stats() for g, c in clients.items()},
    }
    payload["elapsed_s"] = time.perf_counter() - t0
    payload["complete"] = True
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"=== E8 DONE in {payload['elapsed_s']:.1f}s | calls={total_calls} | errors={total_errors} | "
          f"in_tok={total_in:,} | out_tok={total_out:,} | est=${payload['usage_total']['est_usd_official_rate']:.4f} ===",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
