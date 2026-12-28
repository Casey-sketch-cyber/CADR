"""Shared look of the data figures: one colour per method, Arial, vector output."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parents[1]
PREVIEW = FIGURES / "preview"

INK, INK_SOFT, GRID = "#1c1e21", "#5b6470", "#e4e7eb"
NONE, AVERAGING, OLDEST, OLD_SIDE = "#c9cdd3", "#e39a2d", "#15846a", "#1f55b0"
AVERAGING_TINT, OLD_SIDE_TINT = "#f3cf9a", "#a3bfe6"
# Charts with several bars per group add a pattern, so that the rules stay apart without colour: (pattern, its colour).
HATCH = {AVERAGING: ("////", "#f8ddb0"), OLDEST: ("....", "#a9d6c9")}

MM = 1 / 25.4
FULL_WIDTH, COLUMN_WIDTH = 160 * MM, 76 * MM  # text and column width of the journal class
LABEL, TICK, PANEL = 8.0, 8.0, 9.5


def use_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": LABEL,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "axes.labelsize": LABEL, "axes.titlesize": LABEL, "legend.fontsize": LABEL,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#9aa1ab", "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "legend.frameon": False, "legend.handlelength": 1.1, "legend.handleheight": 0.9,
        "hatch.linewidth": 0.7, "legend.columnspacing": 1.4, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
        "figure.dpi": 150, "savefig.dpi": 300,
    })


ERROR = {"ecolor": INK, "elinewidth": 0.7, "capsize": 1.5, "capthick": 0.7}


def bars(axis, positions, rows, width, color, *, horizontal=False, patterned=False, label=None, zorder=3):
    """Draw bars from result rows holding mean, ci95_low and ci95_high."""
    means = [row["mean"] for row in rows]
    low = [max(0.0, row["mean"] - row["ci95_low"]) for row in rows]
    high = [max(0.0, row["ci95_high"] - row["mean"]) for row in rows]
    options = {"color": color, "linewidth": 0, "label": label, "zorder": zorder, "error_kw": {**ERROR, "zorder": zorder + 1}}
    if patterned and color in HATCH:
        options.update(zip(("hatch", "edgecolor"), HATCH[color]))
    if horizontal:
        return axis.barh(positions, means, height=width, xerr=[low, high], **options)
    return axis.bar(positions, means, width=width, yerr=[low, high], **options)


def panel(figure, axis, letter, *, dx=0.0, dy=0.0) -> None:
    """Bold lowercase part letter at the top-left corner of a panel, in figure millimetres."""
    box = axis.get_position()
    width, height = figure.get_size_inches()
    figure.text(box.x0 + dx * MM / width, box.y1 + dy * MM / height, letter,
                fontsize=PANEL, fontweight="bold", ha="left", va="bottom", color=INK)


def swatch(color, *, patterned=False):
    patch = Rectangle((0, 0), 1, 1, facecolor=color, linewidth=0)
    if patterned and color in HATCH:
        patch.set(**dict(zip(("hatch", "edgecolor"), HATCH[color])))
    return patch


def save(figure, name: str) -> None:
    PREVIEW.mkdir(parents=True, exist_ok=True)
    metadata = {"Creator": None, "Producer": None, "CreationDate": None}
    figure.savefig(FIGURES / f"{name}.pdf", dpi=600, metadata=metadata)  # the resolution matters only for renders
    figure.savefig(PREVIEW / f"{name}.png", dpi=300, metadata={"Software": None})
    plt.close(figure)
    print(name)
