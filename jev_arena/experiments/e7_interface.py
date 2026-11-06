"""E7 interface cost: free-text LLM decisions vs typed Jev decisions on the same states.

For each game, N states (full 100, quick 15) are sampled from realistic play
with the E1 sampler (Tetris: El-Tetris clean + GarbageBench games; Backgammon:
heuristic self-play), seeds ``common.eval_seeds(game, ., offset=200_000)``, at
most 4 states per game spread over the game (``SAMPLING``), so N states come
from >= N/4 games. Only
the ``action`` Choice is asked (the LLM answers no other head natively).

Engines: ``llm-1.5b`` / ``llm-7b`` in ``index`` style (reply = option number)
and ``json`` style (``{"choice": k, "reason": ...}``), and the typed System-One
``jev`` (current champion). References, computed once per state:
primary Tetris ``deep`` (3-ply expectimax) / Backgammon ``jev-2ply``
(exhaustive, no clock); secondary Tetris ``el-tetris`` / Backgammon ``search2``
(heuristic leaves, independent of the Jev net, so Jev's agreement with it is
not inflated by sharing an evaluator).

LLM answers are scored on the *decoded text*: in index style ``MLXLLMEngine``
returns the digit-logit argmax as its choice; E7 uses the parsed greedy reply
(``meta['greedy_choice']``) for ``status`` / ``agree`` / ``first_position_rate``
and keeps the logit argmax as ``logit_choice`` / ``agree_logit`` (rows also
store ``prob_source`` and ``greedy_agrees``).

Per decision ``status``: ``ok`` (a legal option), ``parse_fail`` (no integer /
no JSON object / no ``choice`` key / non-integer choice) or ``invalid`` (parsed
but out of range / not a legal option). In a game a non-``ok`` answer is a
missed move (Tetris: the piece drops where it is; Backgammon: fallback move).

Summary fields per (game, engine): ``valid_rate``, ``parse_fail_rate``,
``invalid_rate``; ``agree`` with the primary reference (invalid = disagree) and
its 95 % CI from a bootstrap over games (``agree_ci95``; states of one game are
correlated; None with < 2 games), the naive per-state ``agree_ci95_wilson``,
``n_games``, ``agree_logit``, ``greedy_agrees_rate``, ``prob_source`` counts, ``agree_given_valid``, ``agree_secondary``, ``chance``
(mean 1/#options); ``p_ref`` = mean probability the engine put on the primary
reference's move; ``latency`` (wall ms summary, live) and ``cpu``; LLM:
``ttft_ms`` median, ``generated_tokens`` / ``prompt_tokens`` / ``output_chars``
(mean, p90, max), ``parse_errors`` counts, ``truncated_frac`` (options not shown
to the LLM, > 40), ``first_position_rate`` next to ``first_position_chance``.

Time cap: ``--max-seconds`` (quick default 45 s) stops an engine after >= 5
states once exceeded (``truncated``). Every engine visits the states in the same
seeded random order, so a truncated engine covers a random subset; per engine
``paired_vs_jev`` gives its and Jev's agreement on exactly its states with the
difference and a game-cluster bootstrap CI, and ``reference_agreement_same_states``
the deep-vs-secondary reference agreement there.

Latency here is live wall time (the point is the interface cost of the same
call), with load average before / after each engine; compare with E1 traces.

CLI: ``python -m jev_arena.experiments.e7_interface [--quick] [--n N] [--games ..] [--engines ..]``.
Expected time on the loaded M4: quick ~7-10 min, full ~45-90 min (7B JSON dominates).
Outputs: results[/quick]/e7_interface.json, figures/e7_interface[_quick].png/.pdf.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import common as C
from .e1_latency import LatState, eval_order, sample_states, unload_llms

NAME = "e7_interface"
ENGINES = ("jev", "llm-1.5b", "llm-1.5b-json", "llm-7b", "llm-7b-json")
REFS = {"tetris": ("deep", "el-tetris"), "backgammon": ("jev-2ply", "search2")}
N_STATES = {False: 100, True: 15}
SEED_OFFSET = 200_000
# few states per game, spread over the game (Tetris clean games run 300 pieces, GarbageBench
# games ~50-90; backgammon games ~40-60 non-forced decisions), so states are not clustered
SAMPLING = {"tetris": {"stride": (73, 17), "per_episode": 4}, "backgammon": {"stride": 11, "per_episode": 4}}
N_BOOT = 2000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cluster_ci(values: Sequence[float], clusters: Sequence[Any], n_boot: int = N_BOOT, seed: int = 0,
               level: float = 0.95) -> tuple[float | None, float | None]:
    """Percentile CI of the mean of ``values`` from a bootstrap that resamples whole
    clusters (games) with replacement; (None, None) with fewer than 2 clusters."""
    groups: dict[Any, list[float]] = {}
    for v, c in zip(values, clusters):
        groups.setdefault(c, []).append(float(v))
    if len(groups) < 2:
        return None, None
    sums = np.array([sum(g) for g in groups.values()])
    cnts = np.array([len(g) for g in groups.values()])
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(n_boot, len(groups)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def reference_choices(make: Callable[[str], Any], states: Sequence[LatState],
                      names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """{ref name: {"choices": [...], "info": provenance, "latency": summary}} on ``states``."""
    out = {}
    for nm in names:
        eng = make(nm)
        ch, lat = [], []
        for s in states:
            res, w, _ = C.timed_decide(eng, *s.request(None, heads=False))
            ch.append(res.choice("action"))
            lat.append(w)
        out[nm] = {"choices": ch, "info": C.engine_info(eng), "latency": C.lat_summary(lat)}
    return out


def classify(choice: str | None, options: Mapping[str, str], meta: Mapping[str, Any]) -> str:
    """'ok' / 'parse_fail' / 'invalid' (see module docstring)."""
    err = meta.get("parse_error")
    if err == "out_of_range":
        return "invalid"
    if err is not None or (meta.get("parse_ok") is False):
        return "parse_fail"
    return "ok" if choice in options else ("parse_fail" if choice is None else "invalid")


def greedy_answer(ans: Any, meta: Mapping[str, Any]) -> tuple[str | None, int | None]:
    """(choice, shown position) of the *decoded text*. With digit logits ``MLXLLMEngine``
    returns the logit argmax as its choice; the parsed greedy reply is ``meta['greedy_choice']``
    and its position is re-parsed from the raw reply."""
    if meta.get("prob_source") == "digit_logits" and "greedy_choice" in meta:
        from ..engines.llm_mlx import parse_index
        return meta["greedy_choice"], parse_index(str(meta.get("raw", "")))[0]
    return ans.choice, meta.get("shown_position")


def evaluate(engine: Any, states: Sequence[LatState], ref: Sequence[str | None],
             ref2: Sequence[str | None], max_seconds: float | None = None,
             min_rows: int = 5, order_seed: int | None = 0) -> list[dict[str, Any]]:
    """One row per state: status, choice, agreement, latency, token counts, raw text.

    States are visited in a seeded random order (``e1_latency.eval_order``; same order
    for every engine), so an engine stopped early (once ``max_seconds`` have elapsed
    and at least ``min_rows`` states are done) is scored on a random subset. ``status``
    / ``choice`` / ``agree`` are those of the decoded text (``greedy_answer``); the
    engine's returned choice (LLM index style: digit-logit argmax) is ``logit_choice``
    / ``agree_logit``."""
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    order = eval_order(range(len(states)), order_seed) if order_seed is not None else list(range(len(states)))
    for i in order:
        s = states[i]
        if max_seconds is not None and len(rows) >= min_rows and time.perf_counter() - t0 > max_seconds:
            break
        state, qs = s.request(None, heads=False)
        res, w, c = C.timed_decide(engine, state, qs)
        m = res.meta or {}
        ans = res.answers["action"]
        ch, pos = greedy_answer(ans, m)
        st = classify(ch, qs["action"].options, m)
        ok = st == "ok"
        lch = ans.choice if ans.choice in qs["action"].options else None
        rows.append({
            "state": i, "game_seed": s.seed, "kind": s.kind, "status": st, "choice": ch if ok else None,
            "n_options": len(qs["action"].options),
            "agree": bool(ok and ch == ref[i]), "agree2": bool(ok and ch == ref2[i]),
            "logit_choice": lch, "agree_logit": bool(lch is not None and lch == ref[i]),
            "prob_source": m.get("prob_source"), "greedy_agrees": m.get("greedy_agrees"),
            "p_ref": float(ans.probabilities.get(ref[i], 0.0)) if ref[i] is not None else 0.0,
            "confidence": float(ans.confidence), "wall_ms": w, "cpu_ms": c,
            "llm": "parse_ok" in m, "parse_error": m.get("parse_error"),
            "generated_tokens": int(m.get("generated_tokens", 0)), "prompt_tokens": int(m.get("prompt_tokens", 0)),
            "ttft_ms": m.get("ttft_ms"), "raw": str(m.get("raw", ""))[:160],
            "truncated": int(m.get("truncated_options", 0)) > 0, "shown_position": pos,
            "n_shown": m.get("n_shown"),
        })
    return rows


def _stats(xs: Sequence[float]) -> dict[str, float | None]:
    a = np.asarray(xs, float)
    return {"mean": float(a.mean()), "p90": float(np.percentile(a, 90)), "max": float(a.max())} if a.size \
        else {"mean": None, "p90": None, "max": None}


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summary fields of one (game, engine) (see module docstring)."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    cnt = Counter(r["status"] for r in rows)
    k = sum(r["agree"] for r in rows)
    nv = cnt["ok"]
    games = [r.get("game_seed") for r in rows]
    lo, hi = cluster_ci([r["agree"] for r in rows], games)
    out: dict[str, Any] = {
        "n": n, "n_games": len(set(games)), "states": sorted(r["state"] for r in rows),
        "valid_rate": nv / n, "parse_fail_rate": cnt["parse_fail"] / n, "invalid_rate": cnt["invalid"] / n,
        "agree": k / n, "agree_ci95": [lo, hi], "agree_ci95_wilson": list(wilson(k, n)),
        "agree_logit": sum(r.get("agree_logit", r["agree"]) for r in rows) / n,
        "agree_given_valid": k / nv if nv else None,
        "agree_secondary": sum(r["agree2"] for r in rows) / n,
        "chance": float(np.mean([1.0 / r["n_options"] for r in rows])),
        "p_ref": float(np.mean([r["p_ref"] for r in rows])),
        "mean_confidence": float(np.mean([r["confidence"] for r in rows])),
        "latency": C.lat_summary([r["wall_ms"] for r in rows]), "cpu": C.lat_summary([r["cpu_ms"] for r in rows]),
    }
    if any(r["llm"] for r in rows):
        sp = [r for r in rows if r["shown_position"] is not None and r["n_shown"]]
        out.update({
            "ttft_ms": float(np.median([r["ttft_ms"] for r in rows if r["ttft_ms"] is not None] or [np.nan])),
            "generated_tokens": _stats([r["generated_tokens"] for r in rows]),
            "prompt_tokens": _stats([r["prompt_tokens"] for r in rows]),
            "output_chars": _stats([len(r["raw"]) for r in rows]),
            "parse_errors": dict(Counter(r["parse_error"] for r in rows if r["parse_error"])),
            "truncated_frac": float(np.mean([r["truncated"] for r in rows])),
            "first_position_rate": float(np.mean([r["shown_position"] == 1 for r in sp])) if sp else None,
            "first_position_chance": float(np.mean([1.0 / r["n_shown"] for r in sp])) if sp else None,
            "prob_source": dict(Counter(str(r.get("prob_source")) for r in rows)),
            "greedy_agrees_rate": (float(np.mean(ga)) if (ga := [bool(r["greedy_agrees"]) for r in rows
                                                              if r.get("greedy_agrees") is not None]) else None),
        })
    else:
        out.update({"generated_tokens": _stats([0] * n), "output_chars": _stats([0] * n), "parse_errors": {}})
    return out


def paired(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Agreement of engines a and b on the states both answered (b usually = Jev, never
    truncated), their difference a - b and its game-cluster bootstrap 95 % CI."""
    b = {r["state"]: r for r in rows_b}
    common = [r for r in rows_a if r["state"] in b]
    if not common:
        return None
    d = [float(r["agree"]) - float(b[r["state"]]["agree"]) for r in common]
    lo, hi = cluster_ci(d, [r.get("game_seed") for r in common])
    return {"n": len(common), "n_games": len({r.get("game_seed") for r in common}),
            "agree": float(np.mean([r["agree"] for r in common])),
            "agree_other": float(np.mean([b[r["state"]]["agree"] for r in common])),
            "diff": float(np.mean(d)), "diff_ci95": [lo, hi]}


# ------------------------------------------------------------------ figure

def plot(res: Mapping[str, Any], quick: bool) -> list:
    """2 x 3 grid (game x metric): valid-answer rate, agreement with reference, median latency."""
    import matplotlib.pyplot as plt
    from ..viz.style import GREY, TEXT, apply_style, color_for, label_for, savefig
    apply_style("slide")
    games = [g for g in C.GAMES if g in res["games"]]
    fig, axes = plt.subplots(len(games), 3, figsize=(14, 4.2 * len(games)), squeeze=False)
    short = {"jev": "Jev", "llm-1.5b": "1.5B", "llm-1.5b-json": "1.5B\nJSON", "llm-7b": "7B",
             "llm-7b-json": "7B\nJSON"}
    for row, g in zip(axes, games):
        gr = res["games"][g]
        names = [e for e in ENGINES if e in gr["engines"] and gr["engines"][e]["summary"].get("n")]
        if not names:                                   # every engine failed: leave the row empty
            for ax in row:
                ax.set_axis_off()
            row[0].text(0.5, 0.5, f"{g}: no successful engine", transform=row[0].transAxes, ha="center")
            continue
        S = [gr["engines"][e]["summary"] for e in names]
        ci = [s["agree_ci95"] if s["agree_ci95"][0] is not None else [s["agree"], s["agree"]] for s in S]
        x = np.arange(len(names))
        cols = [color_for(e) for e in names]
        ref = REFS[g][0]
        panels = [("valid answer (%)", [100 * s["valid_rate"] for s in S], None),
                  (f"agrees with {label_for(ref)} (%)", [100 * s["agree"] for s in S],
                   [[100 * (s["agree"] - c[0]) for s, c in zip(S, ci)],
                    [100 * (c[1] - s["agree"]) for s, c in zip(S, ci)]]),
                  ("median latency (ms, log)", [s["latency"]["median"] for s in S],
                   [[s["latency"]["median"] - s["latency"]["p10"] for s in S],
                    [s["latency"]["p90"] - s["latency"]["median"] for s in S]])]
        for j, (ax, (lab, vals, err)) in enumerate(zip(row, panels)):
            if j < 2:
                ax.bar(x, vals, width=0.62, color=cols)
            else:                                       # log scale: point + p10-p90 range, no bars
                ax.scatter(x, vals, s=90, color=cols, zorder=3)
            if err is not None:
                for xi, v, lo, hi, c in zip(x, vals, err[0], err[1], cols):
                    ax.plot([xi, xi], [v - lo, v + hi], color=TEXT if j < 2 else c, lw=1.4, zorder=2)
            for k, (xi, v) in enumerate(zip(x, vals)):
                top = v + (err[1][k] if err is not None else 0.0)
                txt = f"{v:.0f}" if j < 2 else (f"{v:.2g}" if v < 10 else f"{v:,.0f}")
                ax.text(xi, top * 1.3 if j == 2 else top + 2, txt, ha="center", va="bottom",
                        fontsize=11, color=TEXT)
            ax.set_xticks(x, [f"{short.get(e, e)}\nn={s['n']}" for e, s in zip(names, S)], fontsize=10)
            ax.set_title(f"{'Tetris' if g == 'tetris' else 'Backgammon'}: {lab}", fontsize=13)
            if j < 2:
                ax.set_ylim(0, 112)
            else:
                ax.set_yscale("log")
                ax.set_ylim(min(vals) / 3, max(s["latency"]["p90"] for s in S) * 6)
        ch = 100 * float(np.mean([s["chance"] for s in S]))
        row[1].axhline(ch, color=GREY, lw=1.0, ls=(0, (4, 3)))
        row[1].text(len(names) - 0.45, ch, "chance", ha="left", va="center", fontsize=10, color=GREY)
    fig.suptitle("Interface cost: free-text LLM answers vs typed Jev answers (n states per bar; lines: "
                 "95 % game-cluster bootstrap CI / p10-p90)", x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    return savefig(fig, "e7_interface" + ("_quick" if quick else ""))


# -------------------------------------------------------------------- main

def run(games: Sequence[str], engines: Sequence[str], n: int, *, seed: int = 0,
        runs: Mapping[str, str | None] | None = None, max_seconds: float | None = None,
        log: Any = print) -> dict[str, Any]:
    """States, references, then every engine (LLMs grouped by size, unloaded in between)."""
    runs = runs or {}
    out: dict[str, Any] = {"n": n, "games": {}}
    states = {g: sample_states(g, n, C.eval_seeds(g, 2000, offset=SEED_OFFSET), **SAMPLING[g]) for g in games}
    for g in games:
        refs = reference_choices(lambda nm: C.make_engine(g, nm, run=runs.get(g), seed=seed), states[g], REFS[g])
        r1, r2 = (refs[r]["choices"] for r in REFS[g])
        out["games"][g] = {
            "states": {"n": len(states[g]), "n_games": len({s.seed for s in states[g]}),
                       "seeds": sorted({s.seed for s in states[g]}), "sampling": SAMPLING[g],
                       "per_state": [{"seed": s.seed, "kind": s.kind, "pieces" if g == "tetris" else "turn":
                                      s.obs.get("pieces", s.obs.get("turn"))} for s in states[g]],
                       "kinds": dict(Counter(s.kind for s in states[g])),
                       "n_options": C.lat_summary([len(s.obs["options"]) for s in states[g]])},
            "references": {k: {"info": v["info"], "latency": v["latency"]} for k, v in refs.items()},
            "reference_agreement": float(np.mean([a == b for a, b in zip(r1, r2)])),
            "reference_choices": {k: v["choices"] for k, v in refs.items()}, "engines": {}}
        log(f"  {g}: {len(states[g])} states; {REFS[g][0]} vs {REFS[g][1]} agree "
            f"{out['games'][g]['reference_agreement']:.2f}")
    size = None
    for e in engines:
        sz = e.split("-")[1] if e.startswith("llm-") else None
        if sz and size and sz != size:
            unload_llms()
        size = sz or size
        for g in games:
            gr = out["games"][g]
            r1, r2 = (gr["reference_choices"][r] for r in REFS[g])
            try:
                eng = C.make_engine(g, e, run=runs.get(g), seed=seed)
                if hasattr(eng, "warmup"):
                    eng.warmup()                      # model load + prefill, untimed
                la0 = list(os.getloadavg())
                rows = evaluate(eng, states[g], r1, r2, max_seconds, order_seed=seed)
                la1 = list(os.getloadavg())
            except Exception as ex:                   # noqa: BLE001 - record and continue
                log(f"  {g}:{e} ERROR {type(ex).__name__}: {ex}")
                gr["engines"][e] = {"error": f"{type(ex).__name__}: {ex}", "summary": {}}
                continue
            s = summarize(rows)
            gr["engines"][e] = {"summary": s, "rows": rows, "info": C.engine_info(eng),
                                "truncated": len(rows) < len(states[g]),
                                "loadavg_before": la0, "loadavg_after": la1}
            log(f"  {g}:{e:14s} valid {s['valid_rate']:.2f} (parse-fail {s['parse_fail_rate']:.2f}, "
                f"invalid {s['invalid_rate']:.2f}) agree {s['agree']:.2f} [{s['agree_ci95'][0]:.2f},"
                f"{s['agree_ci95'][1]:.2f}] chance {s['chance']:.3f} | median {s['latency']['median']:.1f} ms, "
                f"gen tok {s['generated_tokens']['mean']:.1f} | n {s['n']} ({s['n_games']} games) "
                f"| load {la0[0]:.0f}")
    if size:
        unload_llms()
    for g, gr in out["games"].items():                # paired comparisons on each engine's own states
        r1, r2 = (gr["reference_choices"][r] for r in REFS[g])
        jev = gr["engines"].get("jev", {}).get("rows")
        for e, er in gr["engines"].items():
            if "rows" not in er:
                continue
            idx = [r["state"] for r in er["rows"]]
            er["reference_agreement_same_states"] = float(np.mean([r1[i] == r2[i] for i in idx]))
            if jev is not None and e != "jev":
                er["paired_vs_jev"] = pv = paired(er["rows"], jev)
                if pv:
                    ci = pv["diff_ci95"]
                    log(f"  {g}:{e:14s} vs jev on same {pv['n']} states: {pv['agree']:.2f} vs "
                        f"{pv['agree_other']:.2f}, diff {pv['diff']:+.2f}"
                        + (f" [{ci[0]:+.2f},{ci[1]:+.2f}]" if ci[0] is not None else " (1 game, no CI)"))
    return out


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--n", type=int, default=None, help="states per game (default: full 100, quick 15)")
    ap.add_argument("--games", default=",".join(C.GAMES))
    ap.add_argument("--engines", default=",".join(ENGINES))
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="time cap per (game, engine), >= 5 states (default: quick 45 s, full none)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved results")
    a = ap.parse_args(argv)
    if a.plot_only:
        res = C.load_results(NAME, a.quick)
        print(plot(res, a.quick))
        return res
    n = a.n or N_STATES[a.quick]
    games = [g for g in a.games.split(",") if g]
    engines = [e for e in a.engines.split(",") if e]
    m0, t0 = C.machine_info(), time.time()
    print(f"E7 interface ({'quick' if a.quick else 'full'}), n={n}, load {m0['loadavg'][0]:.0f}")
    cap = a.max_seconds if a.max_seconds is not None else (45.0 if a.quick else None)
    res = run(games, engines, n, seed=a.seed, runs={"tetris": a.run_tetris, "backgammon": a.run_backgammon},
              max_seconds=cap)
    res["elapsed_s"] = time.time() - t0
    cfg = {"games": games, "engines": engines, "n": n, "seed": a.seed, "refs": REFS,
           "seed_offset": SEED_OFFSET, "latency": "live wall time", "quick": a.quick, "max_seconds": cap}
    p = C.write_results(NAME, res, a.quick, cfg, m0)
    figs = [] if a.no_plot else plot(res, a.quick)
    print(f"wrote {p}" + "".join(f", {f}" for f in figs) + f" ({res['elapsed_s']:.0f} s)")
    return res


if __name__ == "__main__":
    main()
