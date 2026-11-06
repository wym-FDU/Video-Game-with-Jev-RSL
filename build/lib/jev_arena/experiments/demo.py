"""Demo assets for slides: real-time Tetris GIF, typed-answer figures, architecture diagram.

Run::

    python -m jev_arena.experiments.demo [--quick] [--live] [--seed S] [--pieces N]
        [--metric wall|cpu|mixed] [--gen-tetris K] [--gen-backgammon K]

Outputs (``--quick`` writes figures to figures/quick/ and results to results/quick/):

- ``demo_tetris_realtime.gif``: same seed, level 19 real-time, Jev vs Qwen2.5-1.5B vs
  deep-wide search side by side; each panel shows the board before the piece, where
  the piece actually went (teal = the engine's answer was executed, red = the piece
  locked before the answer arrived or while it was being input, orange = path
  diverted), the decision latency with the clock it was charged on,
  the outcome and the running line count.
- ``demo_tetris_frame_<k>.png``: 16:9 keyframes of the same race.
- ``demo_jev_probs.png`` / ``demo_bg_probs.png``: one Jev decision with its full typed
  answer (Choice top-5 + confidence, Noul, Score).
- ``architecture.png``: System One / router / System Two pipeline and the RSL loop.
- ``results/demo.json``: provenance (machine, load average, champion gen + sha256,
  trace source), the race statistics and the selected decisions.

Latency. Default = trace-driven (``common.TraceLatency``): each decision's latency
is sampled (seeded) from the E1 trace ``results/latency_traces.json``. All race
engines are charged on ONE clock (``--metric``, default ``wall``: E1's wall-time
traces, measured in the same session under the same load). ``cpu`` uses process CPU
time (load-robust for CPU-bound search, but meaningless for the GPU-bound LLMs);
``mixed`` is E1's default trace (CPU for CPU engines, wall for LLMs) and is NOT a
fair comparison: it favours the CPU engines by the load factor (~7x at load ~100).
The metric is printed in every panel and recorded per engine (``trace_sources``).
If E1 lacks an engine a small inline trace is measured with the same metric.
``--live`` uses the real wall-clock latency of each call instead.

Reproducibility: ``--gen-tetris K`` / ``--gen-backgammon K`` pin a generation
(engine ``jev-gen<K>``) instead of the current champion; the race's ``jev`` uses the
pinned Tetris generation too. Without them the latest champion is used and its
gen + sha256 are recorded in ``models``.

Danger sanity check: the Noul danger tile is only drawn if the head is informative
on the figure's own game; if P(danger) > 0.9 on >= 95 % of decisions of a game that
did not top out, the tile shows "n/a (saturated)" and ``danger_check.ok`` is false.

Skip optimisation (trace mode only): when a sampled latency exceeds the time to
lock, the session locks the piece without reading the answer, so the engine call is
skipped (``common.TraceLatency``; identical trajectory, see tests).

Expected time on the loaded M4 (load ~100): quick ~3-6 min, full ~10-20 min
(dominated by LLM / deep-wide calls whose sampled latency fits before the lock).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from ..games import backgammon as bg
from ..games import tetris as tt
from ..viz import style as S
from ..viz.boards import placement_cells, render_backgammon, render_tetris
from . import common as C

NAME = "demo"
RACE_ENGINES = ("jev", "llm-1.5b", "deep-wide")
LEVEL = 19
METRICS = ("wall", "cpu", "mixed")
REASON_TEXT = {"executed": "executed", "locked_before_answer": "locked before answer",
               "locked_during_input": "locked during input",
               "path_diverted": "path diverted", "path_blocked": "path blocked",
               "deadline_missed": "no answer", "invalid_option": "invalid answer"}
REASON_COLOR = {"executed": S.TEAL, "locked_before_answer": S.RED, "locked_during_input": S.RED,
                "path_diverted": S.ORANGE, "path_blocked": S.ORANGE, "deadline_missed": S.RED,
                "invalid_option": S.RED}
DANGER_SAT = (0.9, 0.95)          # (P threshold, fraction of decisions) => saturated head


# ------------------------------------------------------------------ traces

def trace_states(n: int, level: int = LEVEL) -> list[dict]:
    """n seeded mid-game real-time Tetris observations (E1 latency seeds; El-Tetris played
    turn-based for 5..34 pieces so the stacks are realistic)."""
    from ..engines.heuristic_tetris import TetrisElTetris
    el, out = TetrisElTetris(), []
    for seed in C.latency_seeds("tetris", n):
        s = tt.TetrisSession(seed, level=level, realtime=True)
        for _ in range(5 + seed % 30):
            if s.done:
                break
            obs = s.observation()
            s.step(el.decide(dict(obs, _session=s), tt.tetris_questions(obs, ("action",))).choice(), 0.0)
        if not s.done:
            out.append(s.observation())
    return out


def inline_trace(name: str, states: Sequence[dict], run: str | None = None,
                 metric: str = "mixed") -> dict[str, Any]:
    """Measure ``name`` on ``states`` (one untimed warm-up call first). Returns the
    wall and CPU samples plus ``samples`` on ``metric`` (mixed = CPU, wall for LLMs)."""
    eng = C.make_engine("tetris", name, run=run)
    qs = lambda o: tt.tetris_questions(o, ("action",))          # noqa: E731
    eng.decide(states[0], qs(states[0]))
    wall, cpu = [], []
    for o in states:
        _, w, c = C.timed_decide(eng, o, qs(o))
        wall.append(w)
        cpu.append(c)
    if metric == "mixed":
        metric = "wall" if name.startswith("llm") else "cpu"
    return {"samples": wall if metric == "wall" else cpu, "metric": metric, "wall_ms": wall, "cpu_ms": cpu,
            "loadavg": C.machine_info()["loadavg"]}


def load_metric_traces(path: str | Path | None = None, metric: str = "wall"
                       ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, str]], str]:
    """E1 traces on ONE clock: (traces[game][engine], metric_of[game][engine], file).
    ``wall`` / ``cpu`` read ``traces_<metric>``; ``mixed`` reads E1's default ``traces``
    (per-engine metric from ``sources``). Engines missing on that clock are absent."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    cands = [Path(path)] if path is not None else [C.traces_path(False), C.traces_path(True)]
    for p in cands:
        if p.exists():
            d = json.loads(p.read_text())
            tr = d.get("traces", d) if metric == "mixed" else d.get(f"traces_{metric}", {})
            src = d.get("sources", {})
            mof = {g: {e: (src.get(f"{g}:{e}", {}).get("metric", "?") if metric == "mixed" else metric)
                       for e in es} for g, es in tr.items()}
            return tr, mof, str(p)
    raise FileNotFoundError(f"no latency traces at {[str(c) for c in cands]}")


def get_traces(names: Sequence[str], path: str | None, n_inline: int, run: str | None,
               log=print, metric: str = "wall") -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Tetris traces for ``names`` on ``metric``: from the E1 file where available,
    else measured inline on the same metric. ``sources[name]['metric']`` = clock used."""
    try:
        all_tr, mof, src = load_metric_traces(path, metric)
        tr, mof = dict(all_tr.get("tetris", {})), mof.get("tetris", {})
    except FileNotFoundError:
        tr, mof, src = {}, {}, None
    out, sources, states = {}, {}, None
    for n in names:
        if tr.get(n):
            out[n], sources[n] = tr[n], {"source": src, "metric": mof.get(n, metric),
                                         "summary": C.lat_summary(tr[n])}
            continue
        states = states if states is not None else trace_states(n_inline)
        log(f"  no E1 {metric} trace for {n}: measuring inline on {len(states)} states")
        m = inline_trace(n, states, run, metric)
        out[n] = m.pop("samples")
        sources[n] = {"source": "inline", **m, "summary": C.lat_summary(out[n])}
    return out, sources


# --------------------------------------------------------------- the race

def record_tetris(engine: Any, seed: int, n_pieces: int, level: int = LEVEL) -> list[dict]:
    """Play up to n_pieces real-time; frame = pre-move obs + what actually happened."""
    s = tt.TetrisSession(seed, level=level, realtime=True)
    frames: list[dict] = []
    while not s.done and len(frames) < n_pieces:
        obs = s.observation()
        opts = {o.id: o.payload for o in s.legal_options()}
        res, wall, _ = C.timed_decide(engine, dict(obs, _session=s), tt.tetris_questions(obs, ("action",)))
        lat = float(res.meta.get("sim_latency_ms", wall)) if res.meta else wall
        info = s.step(res.choice("action"), lat).info
        frames.append({"obs": obs, "latency_ms": lat, "reason": info["reason"], "target": info["target"],
                       "executed": info["executed"], "placement": opts.get(info["executed"]),
                       "lines": s.lines, "topped_out": s.topped_out,
                       "skipped_call": bool(res.meta.get("skipped_call", False))})
    return frames


def race_stats(frames: Sequence[dict], engine: Any) -> dict[str, Any]:
    reasons: dict[str, int] = {}
    for f in frames:
        reasons[f["reason"]] = reasons.get(f["reason"], 0) + 1
    lat = [f["latency_ms"] for f in frames]
    return {"lines": frames[-1]["lines"] if frames else 0, "pieces": len(frames),
            "topped_out": bool(frames and frames[-1]["topped_out"]), "reasons": reasons,
            "latency": C.lat_summary(lat), "latencies_ms": lat,
            "n_calls": getattr(engine, "n_calls", len(frames)), "n_skipped": getattr(engine, "n_skipped", 0),
            "engine": C.engine_info(engine)}


def _fmt_ms(ms: float) -> str:
    return f"{ms:.1f} ms" if ms < 10 else f"{ms:,.0f} ms"


def draw_panel(ax: plt.Axes, name: str, frames: Sequence[dict], i: int, clock: str = "") -> None:
    """One engine's board at piece i (frozen on its last frame after a top-out);
    ``clock`` names the latency metric charged to this engine (e.g. 'wall, E1 trace')."""
    f = frames[min(i, len(frames) - 1)]
    render_tetris(f["obs"], ax, title="", show_hidden=False)
    pl, col = f["placement"], REASON_COLOR.get(f["reason"], S.ORANGE)
    if pl is not None:
        for c, y in placement_cells(f["obs"]["current"], pl):
            if 0 <= y < tt.VISIBLE:
                ax.add_patch(Rectangle((c + 0.05, y + 0.05), 0.9, 0.9, fc=col, ec="white", lw=0.8, zorder=3))
    fs = plt.rcParams["font.size"]
    ax.add_patch(Rectangle((0, tt.VISIBLE + 2.9), 0.5, 0.5, fc=S.color_for(name), ec="none", clip_on=False))
    ax.text(0.8, tt.VISIBLE + 3.15, S.label_for(name), color=S.TEXT, fontsize=fs * 1.05,
            weight="bold", ha="left", va="center")
    ax.text(0, tt.VISIBLE + 0.5, f"lines {f['lines']}", color=S.TEXT, fontsize=fs, ha="left", va="bottom")
    over = i >= len(frames) or (i == len(frames) - 1 and f["topped_out"])
    status = "topped out" if over and f["topped_out"] else REASON_TEXT.get(f["reason"], f["reason"])
    ax.text(0, -0.6, f"latency {_fmt_ms(f['latency_ms'])}" + (f" ({clock})" if clock else ""),
            color=S.TEXT, fontsize=fs * 0.9, va="top")
    ax.text(0, -2.0, status, color=S.RED if status == "topped out" else col, fontsize=fs * 0.9,
            weight="bold", va="top")


def draw_race(fig: plt.Figure, names: Sequence[str], frames: Mapping[str, list[dict]], i: int,
              title: str | None = None, clocks: Mapping[str, str] | None = None) -> None:
    fig.clf()
    top = 0.80 if title else 0.86
    for k, n in enumerate(names):
        ax = fig.add_axes([0.04 + k * 0.33, 0.16, 0.26, top - 0.16])
        draw_panel(ax, n, frames[n], i, (clocks or {}).get(n, ""))
    if title:
        fig.text(0.04, 0.95, title, fontsize=plt.rcParams["axes.titlesize"], weight="bold",
                 color=S.TEXT, va="top")


def race_gif(names: Sequence[str], frames: Mapping[str, list[dict]], out: Path, fps: float = 3.0,
             clocks: Mapping[str, str] | None = None) -> Path:
    from matplotlib.animation import FuncAnimation, PillowWriter
    n = max(len(f) for f in frames.values())
    fig = plt.figure(figsize=(9.0, 6.0))
    anim = FuncAnimation(fig, lambda i: draw_race(fig, names, frames, i,
                                                  f"Level {LEVEL} real-time Tetris · piece {i + 1}", clocks),
                         frames=n, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return out


# ------------------------------------------------------- typed-answer slides

def _bars(ax: plt.Axes, labels: Sequence[str], values: Sequence[float], hi: int | None,
          title: str, color: str = S.TEAL, fmt: str = "{:.2f}") -> None:
    ys = np.arange(len(labels))[::-1]
    cols = [color if k == hi else S.lighten(color, 0.55) for k in range(len(labels))]
    ax.barh(ys, values, color=cols, height=0.62)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1.0])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=S.GRID, lw=0.6)
    for y, v in zip(ys, values):
        ax.text(min(v, 1.0) + 0.02, y, fmt.format(v), va="center", color=S.TEXT,
                fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_title(title, loc="left", fontsize=plt.rcParams["font.size"])


def _tile(ax: plt.Axes, label: str, value: float, sub: str, color: str) -> None:
    """Stat tile: big number + a thin 0..1 meter."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0, 1.0, label, fontsize=plt.rcParams["font.size"], color=S.TEXT, va="top")
    ax.text(0, 0.56, f"{value:.2f}", fontsize=plt.rcParams["font.size"] * 2.2, color=S.TEXT,
            weight="bold", va="center")
    ax.add_patch(Rectangle((0, 0.28), 1, 0.07, fc=S.lighten(S.GRID, 0.4), ec="none"))
    ax.add_patch(Rectangle((0, 0.28), max(0.0, min(1.0, value)), 0.07, fc=color, ec="none"))
    ax.text(0, 0.12, sub, fontsize=plt.rcParams["xtick.labelsize"], color=S.GREY, va="center")


def _json_box(ax: plt.Axes, doc: Mapping[str, Any]) -> None:
    ax.axis("off")
    txt = json.dumps(doc, indent=1)
    ax.text(0, 1, txt, family="monospace", fontsize=plt.rcParams["xtick.labelsize"] * 0.7,
            color=S.TEXT, va="top", ha="left",
            bbox={"boxstyle": "round,pad=0.5", "fc": "#F5F7FA", "ec": S.GRID})


def danger_check(dangers: Sequence[float], topped_out: bool) -> dict[str, Any]:
    """Is the Noul danger head informative on this game? ``ok`` is False when it says
    P > DANGER_SAT[0] on >= DANGER_SAT[1] of decisions although the game did not top out
    (or the mirror: ~0 everywhere in a game that did top out)."""
    n = max(1, len(dangers))
    hi = sum(d > DANGER_SAT[0] for d in dangers) / n
    lo = sum(d < 1 - DANGER_SAT[0] for d in dangers) / n
    ok = not ((not topped_out and hi >= DANGER_SAT[1]) or (topped_out and lo >= DANGER_SAT[1]))
    return {"ok": ok, "n": len(dangers), "frac_over": hi, "frac_under": lo, "topped_out": topped_out,
            "mean": float(np.mean(dangers)) if dangers else None, "threshold": DANGER_SAT}


def pick_tetris_decision(jev: Any, seed: int, max_pieces: int = 80) -> tuple[dict, Any, int, dict]:
    """Jev plays turn-based; return the decision (pieces >= 15, stack >= 5 high) whose
    confidence is closest to 0.5 (a distribution worth looking at), plus the
    :func:`danger_check` of the whole game."""
    s = tt.TetrisSession(seed, level=0, realtime=False)
    best, best_d, dangers = None, 9.0, []
    while not s.done and s.pieces < max_pieces:
        obs = s.observation()
        res = jev.decide(dict(obs, _session=s), tt.tetris_questions(obs))
        a = res.answers["action"]
        if "danger" in res.answers:
            dangers.append(float(res.answers["danger"].noul))
        d = abs(a.confidence - 0.5)
        if s.pieces >= 15 and max(obs["heights"]) >= 5 and len(a.probabilities) >= 5 and d < best_d:
            best, best_d = (obs, res, s.pieces), d
        s.step(a.choice, 0.0)
    if best is None:
        raise RuntimeError("no suitable Tetris decision found")
    return (*best, danger_check(dangers, s.topped_out))


def _short_tetris(label: str) -> str:
    """'T rotation 1, leftmost column 4' -> 'rot 1, col 4'."""
    try:
        r = label.split("rotation ")[1].split(",")[0]
        return f"rot {r}, col {label.rsplit(' ', 1)[1]}"
    except IndexError:
        return label


def fig_tetris_probs(obs: dict, res: Any, ref: Mapping[str, Any], out_name: str,
                     dcheck: Mapping[str, Any] | None = None) -> dict[str, Any]:
    a, dg, hl = res.answers["action"], res.answers["danger"], res.answers["health"]
    labels = {o["id"]: o["label"] for o in obs["options"]}
    top = sorted(a.probabilities.items(), key=lambda kv: -kv[1])[:5]
    opts = {o.id: o.payload for o in tt.options_from_state(obs)}
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.04, 0.95, "What a typed Jev answer looks like (Tetris)", fontsize=plt.rcParams["axes.titlesize"] * 1.2,
             weight="bold", color=S.TEXT, va="top")
    fig.text(0.04, 0.895, f"one System-One call · {_fmt_ms(res.latency_ms)} wall on a loaded machine · "
             f"{len(a.probabilities)} legal placements scored in one batch · model gen {ref.get('gen')} "
             f"({str(ref.get('sha256', ''))[:8]})", fontsize=plt.rcParams["xtick.labelsize"], color=S.GREY, va="top")
    bax = fig.add_axes([0.03, 0.07, 0.26, 0.76])
    render_tetris(obs, bax, highlight_option=opts.get(a.choice), title="", show_hidden=False)
    bax.set_title(f"piece {obs['current']} · next {obs['preview']} · teal = Jev's choice", loc="left",
                  fontsize=plt.rcParams["xtick.labelsize"], color=S.TEXT)
    cax = fig.add_axes([0.42, 0.50, 0.24, 0.33])
    _bars(cax, [_short_tetris(labels.get(k, k)) for k, _ in top], [p for _, p in top],
          [k for k, _ in top].index(a.choice), "Choice · placement, top 5 of "
          f"{len(a.probabilities)}")
    hax = fig.add_axes([0.42, 0.08, 0.24, 0.30])
    hp = [hl.probabilities[k] for k in tt.HEALTH_LEVELS][::-1]
    _bars(hax, list(tt.HEALTH_LEVELS)[::-1], hp, int(np.argmax(hp)), f"Score · health (E = {hl.score:.2f} / 4)",
          color=S.NAVY)
    _tile(fig.add_axes([0.74, 0.66, 0.22, 0.17]), "Choice confidence", a.confidence,
          "1 − normalised entropy", S.TEAL)
    dax = fig.add_axes([0.74, 0.44, 0.22, 0.17])
    if dcheck is None or dcheck["ok"]:
        _tile(dax, "Noul · danger", dg.noul, "P(top-out within 30 pieces)", S.RED)
    else:                                         # saturated head: do not present it as a prediction
        dax.axis("off")
        dax.text(0, 1.0, "Noul · danger", fontsize=plt.rcParams["font.size"], color=S.TEXT, va="top")
        dax.text(0, 0.56, "n/a", fontsize=plt.rcParams["font.size"] * 2.2, color=S.GREY, weight="bold",
                 va="center")
        dax.text(0, 0.12, f"head saturated: P > {DANGER_SAT[0]} on {dcheck['frac_over']:.0%}\n"
                 "of a game that did not top out", fontsize=plt.rcParams["xtick.labelsize"] * 0.8, color=S.GREY,
                 va="center", linespacing=1.2)
    _json_box(fig.add_axes([0.74, 0.08, 0.22, 0.28]), {
        "action": {"choice": a.choice, "confidence": round(a.confidence, 3),
                   "probabilities": {k: round(p, 3) for k, p in top[:3]} | {"...": "..."}},
        "danger": {"noul": round(dg.noul, 3) if dcheck is None or dcheck["ok"] else "n/a (saturated)"},
        "health": {"score": round(hl.score, 2), "level": tt.HEALTH_LEVELS[int(np.argmax(
            [hl.probabilities[k] for k in tt.HEALTH_LEVELS]))]}})
    S.savefig(fig, out_name, formats=("png",))
    return {"top5": [{"id": k, "label": labels.get(k), "p": p} for k, p in top], "choice": a.choice,
            "confidence": a.confidence, "danger": dg.noul, "health": dict(hl.probabilities),
            "health_score": hl.score, "n_options": len(a.probabilities), "latency_ms": res.latency_ms,
            "danger_check": dict(dcheck) if dcheck is not None else None}


def pick_bg_decision(jev: Any, seed: int) -> tuple[dict, Any]:
    """Jev (player 0) vs heuristic; the Jev decision with >= 5 options and turn >= 6
    whose confidence is closest to 0.5."""
    heur = C.make_engine("backgammon", "heuristic")
    s = bg.BackgammonSession(seed, move_time_ms=None)
    best, best_d = None, 9.0
    while not s.done and s.turn < 120:
        opts = s.legal_options()
        if len(opts) == 1:
            s.step(opts[0].id, 0.0)
            continue
        obs = s.observation()
        res = (jev if s.to_move == 0 else heur).decide(obs, bg.make_questions(opts))
        if s.to_move == 0 and len(opts) >= 5 and s.turn >= 6:
            d = abs(res.answers["action"].confidence - 0.5)
            if d < best_d:
                best, best_d = (obs, res), d
        s.step(res.choice("action"), 0.0)
    if best is None:
        raise RuntimeError("no suitable backgammon decision found")
    return best


def fig_bg_probs(obs: dict, res: Any, ref: Mapping[str, Any], out_name: str) -> dict[str, Any]:
    a, win, oc = res.answers["action"], res.answers["win"], res.answers["outcome"]
    top = sorted(a.probabilities.items(), key=lambda kv: -kv[1])[:5]
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.04, 0.95, "What a typed Jev answer looks like (Backgammon)",
             fontsize=plt.rcParams["axes.titlesize"] * 1.2, weight="bold", color=S.TEXT, va="top")
    fig.text(0.04, 0.895, f"one System-One call · {_fmt_ms(res.latency_ms)} wall · {len(a.probabilities)} legal "
             f"moves (afterstates) scored in one batch · model gen {ref.get('gen')} ({str(ref.get('sha256', ''))[:8]})",
             fontsize=plt.rcParams["xtick.labelsize"], color=S.GREY, va="top")
    bax = fig.add_axes([0.02, 0.10, 0.45, 0.72])
    who = "navy" if obs["to_move"] == 0 else "orange"
    render_backgammon(obs, bax, title=f"{who} (Jev) to move · dice {obs['dice'][0]}-{obs['dice'][1]} · "
                      f"pips {obs['pip_mover']}-{obs['pip_opp']}")
    cax = fig.add_axes([0.60, 0.50, 0.18, 0.33])
    _bars(cax, [k for k, _ in top], [p for _, p in top], 0, f"Choice · move, top 5 of {len(a.probabilities)}")
    lv = list(bg.OUTCOME_LEVELS)[::-1]
    op = [oc.probabilities[k] for k in lv]
    oax = fig.add_axes([0.60, 0.08, 0.18, 0.30])
    _bars(oax, [k.replace("_", " ") for k in lv], op, int(np.argmax(op)), "Score · final outcome", color=S.NAVY)
    _tile(fig.add_axes([0.85, 0.66, 0.13, 0.17]), "Confidence", a.confidence, "1 − norm. entropy", S.TEAL)
    _tile(fig.add_axes([0.85, 0.40, 0.13, 0.17]), "Noul · win", win.noul, "P(side to move wins)", S.NAVY)
    S.savefig(fig, out_name, formats=("png",))
    return {"turn": obs["turn"], "dice": obs["dice"], "top5": [{"id": k, "p": p} for k, p in top],
            "choice": a.choice, "confidence": a.confidence, "win": win.noul, "outcome": dict(oc.probabilities),
            "n_options": len(a.probabilities), "latency_ms": res.latency_ms}


# ------------------------------------------------------------ architecture

def fig_architecture(out_name: str) -> None:
    """Boxes-and-arrows diagram: decision path (top) and the RSL loop (bottom)."""
    fig = plt.figure(figsize=(13.33, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fs = plt.rcParams["font.size"]

    def box(x, y, w, h, title, sub, fc, tc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                    fc=fc, ec="none", zorder=2))
        ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", color=tc,
                fontsize=fs, weight="bold", zorder=3)
        if sub:
            ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", color=tc, fontsize=fs * 0.78,
                    zorder=3, linespacing=1.2)
        return (x, y, w, h)

    def arrow(p, q, text=None, color=S.GREY, rad=0.0, tx=0.0, ty=0.18, ha="center"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=color,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2, zorder=1))
        if text:
            ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, ha=ha, va="bottom",
                    color=S.TEXT, fontsize=fs * 0.72)

    ax.text(0.4, 8.55, "Decision path (every piece / move, under a deadline)", fontsize=fs * 1.1,
            weight="bold", color=S.TEXT, va="center")
    light, h, y = S.lighten(S.GRID, 0.55), 1.3, 6.6
    g = box(0.4, y, 2.3, h, "Game state", "Tetris board + preview\nBackgammon + dice", light, S.TEXT)
    q = box(3.3, y, 2.4, h, "Typed questions", "Choice · Score · Noul", light, S.TEXT)
    j = box(6.3, y, 2.5, h, "Jev · System One", "typed answer + confidence\n< 1 ms", S.TEAL)
    r = box(9.4, y, 2.6, h, "Router", "confidence < τ  and\ntime left > S2 latency ?", S.NAVY)
    a = box(13.3, y, 2.3, h, "Action", "before lock / move clock", light, S.TEXT)
    s2 = box(9.4, 4.25, 2.6, 1.2, "System Two", "deep search · local LLM\n50 ms – seconds", S.ORANGE)
    mid = y + h / 2
    for (x0, w0), (x1, _) in (((g[0], g[2]), (q[0], 0)), ((q[0], q[2]), (j[0], 0)), ((j[0], j[2]), (r[0], 0))):
        arrow((x0 + w0, mid), (x1, mid))
    arrow((r[0] + r[2], mid), (a[0], mid), "no: act on Jev", S.TEAL)
    arrow((r[0] + r[2] / 2, y), (r[0] + r[2] / 2, s2[1] + s2[3]), "yes: escalate", S.ORANGE, tx=0.2, ty=-0.1,
          ha="left")
    arrow((s2[0] + s2[2], s2[1] + s2[3] / 2), (a[0] + a[2] / 2, y), "S2 answer", S.ORANGE, rad=0.25, tx=0.45,
          ty=-0.35, ha="left")

    ax.text(0.4, 0.55, "Recursive self-learning (RSL), one generation", fontsize=fs * 1.1, weight="bold",
            color=S.TEXT, va="center")
    steps = [("Play", "champion Jev_g\nseeded episodes"), ("Relabel", "low-confidence\ndecisions by S2"),
             ("Self-outcome", "TD / MC targets\nfrom own games"), ("Train", "candidate Jev_g+1\nwarm start"),
             ("Paired gate", "same seeds\none-sided p < 0.05"), ("Promote", "new champion\n(registry + sha256)")]
    w, gap, y2, h2 = 2.15, 0.45, 1.25, 1.35
    boxes = []
    for k, (t, sub) in enumerate(steps):
        fc = S.NAVY if t == "Paired gate" else (S.TEAL if t == "Promote" else S.LIGHT_TEAL)
        boxes.append(box(0.4 + k * (w + gap), y2, w, h2, t, sub, fc, "white" if fc != S.LIGHT_TEAL else S.TEXT))
    for b0, b1 in zip(boxes, boxes[1:]):
        arrow((b0[0] + b0[2], y2 + h2 / 2), (b1[0], y2 + h2 / 2))
    pb, gb = boxes[-1], boxes[-2]
    ax.text(gb[0] + gb[2] / 2, y2 - 0.3, "reject: keep champion", ha="center", va="top", color=S.GREY,
            fontsize=fs * 0.72)

    def elbow(pts, color, text, at, ha="left"):
        """Orthogonal connector through ``pts``; arrow head on the last segment."""
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=1.8, zorder=1, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=16, lw=1.8,
                                     color=color, shrinkA=0, shrinkB=2, zorder=1))
        ax.text(*at, text, ha=ha, va="bottom", color=S.TEXT, fontsize=fs * 0.72)

    jx = j[0] + j[2] * 0.25
    px = boxes[0][0] + boxes[0][2] / 2
    elbow([(jx, y), (jx, 4.35), (px, 4.35), (px, y2 + h2)], S.GREY, "logged decisions", (px + 0.15, 4.42))
    tx_, ux = pb[0] + pb[2] / 2, j[0] + j[2] * 0.75
    elbow([(tx_, y2 + h2), (tx_, 3.85), (ux, 3.85), (ux, y)], S.TEAL,
          "promoted Jev serves the decision path", (ux + 0.15, 3.92))
    S.savefig(fig, out_name, formats=("png", "pdf"))


# -------------------------------------------------------------------- main

def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    ap = C.add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--pieces", type=int, default=None, help="pieces in the race (default 60, quick 30)")
    ap.add_argument("--engines", default=",".join(RACE_ENGINES), help="comma-separated race engines")
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--skip-race", action="store_true", help="only the static figures")
    ap.add_argument("--metric", choices=METRICS, default="wall",
                    help="latency clock charged to ALL race engines (trace mode; default wall)")
    ap.add_argument("--gen-tetris", type=int, default=None, help="pin the Tetris Jev generation (default: champion)")
    ap.add_argument("--gen-backgammon", type=int, default=None,
                    help="pin the Backgammon Jev generation (default: champion)")
    args = ap.parse_args(argv)
    t0, m0 = time.time(), C.machine_info()
    S.apply_style("slide")
    prefix = "quick/" if args.quick else ""
    (S.FIGURES / prefix).mkdir(parents=True, exist_ok=True)
    names = [n for n in args.engines.split(",") if n]
    n_pieces = args.pieces or (30 if args.quick else 60)
    seed = C.eval_seeds("tetris", 1, offset=args.seed)[0]
    out: dict[str, Any] = {"figures": {}}
    log = lambda *a: print(*a, flush=True)                      # noqa: E731

    fig_architecture(prefix + "architecture")
    out["figures"]["architecture"] = str(S.FIGURES / f"{prefix}architecture.png")
    log("architecture done")

    jt_name = "jev" if args.gen_tetris is None else f"jev-gen{args.gen_tetris}"
    jb_name = "jev" if args.gen_backgammon is None else f"jev-gen{args.gen_backgammon}"
    jt = C.make_engine("tetris", jt_name, run=args.run_tetris)
    tetris_ref = C.engine_info(jt)
    tseed = C.eval_seeds("tetris", 1, offset=100 + args.seed)[0]
    obs, res, piece, dchk = pick_tetris_decision(jt, tseed)
    if not dchk["ok"]:
        log(f"  WARNING: Tetris gen {tetris_ref.get('gen')} danger head saturated "
            f"({dchk['frac_over']:.0%} of decisions > {DANGER_SAT[0]}, topped_out={dchk['topped_out']}); "
            "danger tile shown as n/a")
    out["tetris_decision"] = {"seed": tseed, "piece": piece,
                              **fig_tetris_probs(obs, res, tetris_ref, prefix + "demo_jev_probs", dchk)}
    out["figures"]["demo_jev_probs"] = str(S.FIGURES / f"{prefix}demo_jev_probs.png")
    jb = C.make_engine("backgammon", jb_name, run=args.run_backgammon)
    bg_ref = C.engine_info(jb)
    bseed = C.eval_seeds("backgammon", 1, offset=args.seed)[0]
    bobs, bres = pick_bg_decision(jb, bseed)
    out["bg_decision"] = {"seed": bseed, **fig_bg_probs(bobs, bres, bg_ref, prefix + "demo_bg_probs")}
    out["figures"]["demo_bg_probs"] = str(S.FIGURES / f"{prefix}demo_bg_probs.png")
    out["models"] = {"tetris": tetris_ref, "backgammon": bg_ref}
    log(f"typed-answer figures done (tetris gen {tetris_ref.get('gen')}, bg gen {bg_ref.get('gen')})")

    if not args.skip_race:
        traces, sources = (None, {"mode": "live"}) if args.live else \
            get_traces(names, args.traces, 6 if args.quick else 30, args.run_tetris, log, args.metric)
        clocks = {n: "live wall" if args.live else f"{sources[n]['metric']}, "
                  f"{'E1' if sources[n]['source'] != 'inline' else 'inline'} trace" for n in names}
        frames, stats = {}, {}
        for k, n in enumerate(names):
            en = jt_name if n == "jev" else n          # pinned generation also plays the race
            eng = C.make_engine("tetris", en, run=args.run_tetris, seed=args.seed) if args.live else \
                C.traced_engine("tetris", en, {en: traces[n]}, seed=args.seed + k, run=args.run_tetris)
            t1 = time.time()
            frames[n] = record_tetris(eng, seed, n_pieces)
            stats[n] = race_stats(frames[n], eng) | {"elapsed_s": time.time() - t1, "clock": clocks[n]}
            log(f"  {n:10s} lines {stats[n]['lines']:3d}  pieces {stats[n]['pieces']:3d}  "
                f"median {stats[n]['latency']['median']:.1f} ms  reasons {stats[n]['reasons']}  "
                f"skipped {stats[n]['n_skipped']}  [{clocks[n]}]  ({stats[n]['elapsed_s']:.0f} s)")
        gif = race_gif(names, frames, S.FIGURES / f"{prefix}demo_tetris_realtime.gif", args.fps, clocks)
        out["figures"]["demo_tetris_realtime"] = str(gif)
        n_max = max(len(f) for f in frames.values())
        keys = sorted({min(n_max - 1, k) for k in (4, n_max // 2, n_max - 1)})
        for k in keys:
            fig = plt.figure(figsize=(13.33, 7.5))
            draw_race(fig, names, frames, k, f"Same pieces, level {LEVEL} real-time · piece {k + 1}", clocks)
            S.savefig(fig, f"{prefix}demo_tetris_frame_{k + 1:02d}", formats=("png",))
        out["figures"]["keyframes"] = [str(S.FIGURES / f"{prefix}demo_tetris_frame_{k + 1:02d}.png") for k in keys]
        out["race"] = {"seed": seed, "level": LEVEL, "n_pieces": n_pieces, "latency_mode":
                       "live" if args.live else "trace", "metric": "live-wall" if args.live else args.metric,
                       "trace_sources": sources, "engines": stats}
    out["elapsed_s"] = time.time() - t0
    cfg = {"seed": args.seed, "quick": args.quick, "live": args.live, "engines": names, "level": LEVEL,
           "pieces": n_pieces, "fps": args.fps, "traces": args.traces, "metric": args.metric,
           "gen_tetris": args.gen_tetris, "gen_backgammon": args.gen_backgammon,
           "run_tetris": args.run_tetris, "run_backgammon": args.run_backgammon}
    path = C.write_results(NAME, out, args.quick, cfg, machine_start=m0)
    log(f"wrote {path} in {out['elapsed_s']:.0f} s; figures in {S.FIGURES / prefix}")
    return out


if __name__ == "__main__":
    main()
