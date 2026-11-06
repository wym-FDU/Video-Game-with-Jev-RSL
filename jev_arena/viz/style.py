"""Shared matplotlib style (course PPT palette) and figure output.

Usage::

    from jev_arena.viz.style import apply_style, color_for, savefig, direct_label
    apply_style()                      # "slide" (default) or "paper"
    fig, ax = plt.subplots()
    ax.plot(x, y, color=color_for("jev"), label="Jev")
    direct_label(ax)                   # labels at line ends instead of a legend
    savefig(fig, "e2_tetris_levels")   # figures/e2_tetris_levels.png (200 dpi) + .pdf

Engine colours are fixed across all figures (``ENGINE_COLORS`` /
``color_for``): Jev = teal, router = navy, search family = orange shades,
El-Tetris / heuristic = blue, LLMs = red shades, random = grey.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")                     # headless; harmless if already set
import matplotlib.pyplot as plt           # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb  # noqa: E402

FIGURES = Path(__file__).resolve().parents[2] / "figures"

NAVY, TEAL, ORANGE = "#1F3864", "#0E8C8C", "#D9731A"
TEXT, GRID = "#404040", "#C9D3DF"
BLUE, RED, GREY, LIGHT_TEAL = "#2E75B6", "#C0504D", "#7F7F7F", "#9FCFCE"
PALETTE = (NAVY, TEAL, ORANGE, BLUE, RED, GREY, LIGHT_TEAL)

ENGINE_COLORS: dict[str, str] = {
    "jev": TEAL, "jev-2ply": "#0A5C5C",
    "router": NAVY,
    "search2": "#EDA25E", "deep": ORANGE, "deep-wide": "#A3520F",
    "el-tetris": BLUE, "heuristic": BLUE,
    "llm-1.5b": "#DE8B88", "llm-7b": RED, "llm-1.5b-json": "#EBB9B7", "llm-7b-json": "#8C2F2C",
    "random": GREY,
}
ENGINE_LABELS: dict[str, str] = {
    "jev": "Jev (System One)", "jev-2ply": "Jev-2ply", "search2": "Search 2-ply", "deep": "Deep search",
    "deep-wide": "Deep search (wide)", "el-tetris": "El-Tetris", "heuristic": "Heuristic",
    "llm-1.5b": "Qwen2.5-1.5B", "llm-7b": "Qwen2.5-7B", "llm-1.5b-json": "Qwen2.5-1.5B (JSON)",
    "llm-7b-json": "Qwen2.5-7B (JSON)", "random": "Random",
}

SIZES = {   # context -> (base font, title, ticks, legend, line width, figure size)
    "slide": (14, 16, 12, 12, 2.2, (8.0, 4.5)),
    "paper": (9, 10, 8, 8, 1.4, (3.5, 2.4)),
}


def apply_style(context: str = "slide") -> None:
    """Set rcParams for slides (16:9, large fonts) or papers (single column)."""
    base, title, tick, leg, lw, size = SIZES[context]
    plt.rcParams.update({
        "figure.figsize": size, "figure.dpi": 100, "figure.facecolor": "white",
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": base, "axes.titlesize": title, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": base,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "legend.fontsize": leg,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": GRID,
        "xtick.color": TEXT, "ytick.color": TEXT, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "lines.linewidth": lw, "lines.markersize": 4 + lw, "patch.linewidth": 0,
        "legend.frameon": False, "legend.handlelength": 1.5,
        "errorbar.capsize": 0, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _family(name: str) -> str:
    n = name.lower()
    if n.startswith("router"):
        return "router"
    if re.match(r"jev-gen\d+$", n):
        return "jev"
    return n


def color_for(name: str) -> str:
    """Stable colour for an engine name ('router:deep:0.4' -> navy, 'jev-gen3' -> teal)."""
    fam = _family(name)
    if fam in ENGINE_COLORS:
        return ENGINE_COLORS[fam]
    for key in sorted(ENGINE_COLORS, key=len, reverse=True):
        if fam.startswith(key):
            return ENGINE_COLORS[key]
    return GREY


def label_for(name: str) -> str:
    """Display label ('router:deep:0.4' -> 'Router (Deep search, tau=0.4)')."""
    if name.startswith("router:"):
        _, s2, tau = name.split(":")
        return f"Router ({ENGINE_LABELS.get(s2, s2)}, τ={tau})"
    m = re.match(r"jev-gen(\d+)$", name)
    return f"Jev gen {m.group(1)}" if m else ENGINE_LABELS.get(name, name)


def ramp(n: int, start: str = LIGHT_TEAL, end: str = NAVY) -> list[str]:
    """n colours from ``start`` to ``end`` (e.g. RSL generations, light = early)."""
    cmap = LinearSegmentedColormap.from_list("ramp", [start, TEAL, end] if start == LIGHT_TEAL else [start, end])
    return [to_hex(cmap(i / max(1, n - 1))) for i in range(n)]


def lighten(color: str, amount: float = 0.5) -> str:
    r, g, b = to_rgb(color)
    return to_hex((r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount))


def direct_label(ax: plt.Axes, lines: Iterable | None = None, labels: Sequence[str] | None = None,
                 dx: float = 0.01, min_gap: float = 0.05) -> None:
    """Label each line at its right end in its own colour (replaces a legend).

    ``min_gap`` = minimum vertical separation in axes fraction; labels are nudged apart."""
    lines = [l for l in (lines if lines is not None else ax.get_lines())
             if len(l.get_xdata()) and not str(l.get_label()).startswith("_")]
    if not lines:
        return
    labels = list(labels) if labels is not None else [str(l.get_label()) for l in lines]
    ax.autoscale_view()                                # finalise limits before mapping
    to_axes = ax.transScale + ax.transLimits           # data -> axes fraction (log-safe)
    pts = []
    for l, lab in zip(lines, labels):
        x, y = float(l.get_xdata()[-1]), float(l.get_ydata()[-1])
        xa, ya = to_axes.transform((x, y))
        pts.append([ya, xa, y, l.get_color(), lab])
    pts.sort(key=lambda p: p[0])
    for i in range(1, len(pts)):                       # push up to keep min_gap
        pts[i][0] = max(pts[i][0], pts[i - 1][0] + min_gap)
    for ya, xa, _, c, lab in pts:
        ax.text(xa + dx, ya, lab, transform=ax.transAxes, color=c, va="center", ha="left",
                fontsize=plt.rcParams["legend.fontsize"], clip_on=False)


def savefig(fig: plt.Figure, name: str, formats: Sequence[str] = ("png", "pdf"),
            dpi: int = 200, close: bool = True) -> list[Path]:
    """Write figures/<name>.<fmt> for each format; returns the paths."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = FIGURES / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi)
        out.append(p)
    if close:
        plt.close(fig)
    return out
