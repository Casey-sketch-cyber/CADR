"""Draw the data figures of the manuscript. Every value is read from a table in source_tables/.

Usage: python paper/figures/src/make_data_figures.py [figure names]
"""

from __future__ import annotations

import csv
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from style import (
    AVERAGING, AVERAGING_TINT, FIGURES, FULL_WIDTH, INK, INK_SOFT, LABEL, MM, NONE, OLD_SIDE, OLD_SIDE_TINT, OLDEST, TICK,
    bars, panel, save, swatch, use_style,
)

TABLES = FIGURES / "source_tables"
ASSETS = FIGURES / "assets"

METHODS = (
    ("none", "No compensation", NONE), ("averaging", "Averaging", AVERAGING),
    ("oldest", "Oldest age", OLDEST), ("old_side", "Old side (ours)", OLD_SIDE),
)
PATTERNS = {
    "iid_in_support": "Jitter", "markov_switching": "Switching", "changepoint_in_support": "Small\njump",
    "drifting_to_long_delay": "Drift", "ood_support_shift": "Long\ndelay", "ood_changepoint": "Large\njump",
}
ROBOTS = {"hopper": "Hopper", "walker2d": "Walker2d", "stackcube": "StackCube"}
NETWORKS = {"wifi_gateway": "WiFi\ngateway", "wifi_internet": "WiFi\ninternet", "5g_tmobile": "5G\nT-Mobile",
            "5g_atnt": "5G\nAT&T", "5g_verizon": "5G\nVerizon"}


def read(name: str) -> list[dict]:
    with (TABLES / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if key.endswith(("mean", "ci95_low", "ci95_high")) and value:
                row[key] = float(value)
    return rows


RESULTS = {(row["block"], row["delay_pattern"], row["method"]): row for row in read("results_by_pattern.csv")}


def axes(figure, left, bottom, width, height, **options):
    """Axes placed in millimetres from the lower-left corner of the figure."""
    total_width, total_height = (size / MM for size in figure.get_size_inches())
    return figure.add_axes((left / total_width, bottom / total_height, width / total_width, height / total_height), **options)


def legend(figure, entries, y, *, x=0.5, **options) -> None:
    handles, labels = zip(*entries, strict=True)
    height = figure.get_size_inches()[1] / MM
    figure.legend(handles, labels, loc="center", bbox_to_anchor=(x, y / height), ncol=len(entries), **options)


def method_entries() -> list:
    return [(swatch(color, patterned=True), name) for _, name, color in METHODS]


def reference_tick(axis, position, value, half_width) -> None:
    axis.plot([position - half_width, position + half_width], [value, value], color=INK, linewidth=1.3,
              solid_capstyle="butt", zorder=6)


def reference_handle():
    return plt.Line2D([], [], color=INK, linewidth=1.3)


def thousands(axis, which="y") -> None:
    target = axis.yaxis if which == "y" else axis.xaxis
    target.set_major_formatter(lambda value, _: f"{value:,.0f}".replace("-", "\N{MINUS SIGN}"))


def grouped(axis, groups, lookup, *, width=0.2) -> None:
    """One group of four bars, in the fixed order of METHODS, per entry of `groups`."""
    for index, (method, _, color) in enumerate(METHODS):
        positions = np.arange(len(groups)) + (index - 1.5) * (width + 0.015)
        bars(axis, positions, [lookup(group, method) for group in groups], width, color, patterned=True)
    axis.set_xlim(-0.55, len(groups) - 0.45)
    axis.set_xticks(range(len(groups)))
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="y")


def portrait(figure, task, x, y, height) -> None:
    """A simulator render of the task standing at (x, y), `height` millimetres tall. Not to one scale."""
    image = np.array(Image.open(ASSETS / "portraits" / f"{task}.png").convert("RGBA"))
    rows, columns = np.nonzero(image[..., 3])
    image = image[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    if task != "stackcube":
        image[image[..., 3] == 0, :3] = [int(INK_SOFT[i:i + 2], 16) for i in (1, 3, 5)]
    width = height * image.shape[1] / image.shape[0]
    inset = axes(figure, x - width / 2, y, width, height)
    inset.imshow(image, interpolation="lanczos", aspect="auto")
    inset.axis("off")


# --------------------------------------------------------------------------- Fig. 3
def fig3_cost() -> None:
    figure = plt.figure(figsize=(FULL_WIDTH, 52 * MM))
    guesses = read("age_hit_rate.csv")

    a = axes(figure, 13, 8, 24, 35)
    shares = [100 * np.mean([float(row[f"{rule}_hit"]) for row in guesses]) for rule in ("posterior_mode", "in_order")]
    a.bar((0, 1), shares, width=0.7, color=(AVERAGING_TINT, OLDEST), linewidth=0, zorder=3)
    for position, value in enumerate(shares):
        a.text(position, 3, f"{value:.0f}%", ha="center", va="bottom", fontsize=TICK, color="white" if position else INK, zorder=7)
    a.set(ylim=(0, 100), yticks=range(0, 101, 25), ylabel="New observations (%)")
    a.set_xticks((0, 1), ("Most\nlikely age", "Oldest\nage"))
    a.set_title("Finds the exact age", pad=6)

    b = axes(figure, 53, 8, 41, 35)
    rules = (("likely_long", AVERAGING_TINT), ("averaging", AVERAGING), ("oldest", OLDEST))
    for position, (method, color) in enumerate(rules):
        row = RESULTS["hopper_all_policies", "average", method]
        bars(b, [position], [row], 0.7, color)
        b.text(position, 105, f"{row['mean']:,.0f}", ha="center", va="bottom", fontsize=TICK, color="white" if method == "oldest" else INK, zorder=7)
    b.set(ylim=(0, 3500), yticks=range(0, 3001, 1000), ylabel="Return")
    b.set_xticks(range(3), ("Most\nlikely age", "Averaging", "Oldest\nage"))
    b.set_title("Controls the robot", pad=6)
    thousands(b)
    for axis, count in ((a, 2), (b, 3)):
        axis.set_xlim(-0.6, count - 0.4)
        axis.tick_params(axis="x", length=0)
        axis.grid(axis="y")

    c = axes(figure, 108, 11, 51, 34)
    c.axvspan(-2.5, 0, color="#f3f4f6", linewidth=0, zorder=0)
    rows = read("age_error_cost.csv")
    for robot, color, dash, marker, label in (("hopper", INK, "-", "o", (0.16, 100)), ("walker2d", INK_SOFT, (0, (4, 2)), "s", (1.12, 60))):
        line = sorted((row for row in rows if row["robot"] == robot), key=lambda row: int(row["age_error_steps"]))
        x = np.array([int(row["age_error_steps"]) for row in line])
        mean, low, high = (np.array([row[f"finished_{key}"] for row in line]) for key in ("mean", "ci95_low", "ci95_high"))
        c.errorbar(x + (0.05 if robot == "walker2d" else 0), mean, yerr=[mean - low, high - mean], color=color, linestyle=dash, marker=marker,
                   markersize=4.2, linewidth=1.4, elinewidth=0.7, capsize=1.5, capthick=0.7, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
    c.set(xlim=(-2.5, 2.5), ylim=(-3, 118), xticks=range(-2, 3), yticks=range(0, 101, 25), xlabel="Error of the age (steps)", ylabel="Runs finished (%)")
    c.set_xticklabels(["\N{MINUS SIGN}2", "\N{MINUS SIGN}1", "exact", "+1", "+2"])
    c.text(-1.25, 116, "too new", ha="center", va="top", fontsize=LABEL, fontweight="bold")
    c.text(1.25, 116, "too old", ha="center", va="top", fontsize=LABEL, fontweight="bold")
    c.grid(axis="y")
    c.legend([plt.Line2D([], [], color=color, linestyle=dash, marker=marker, markersize=4.2, linewidth=1.4, markeredgecolor="white", markeredgewidth=0.5)
              for color, dash, marker in ((INK, "-", "o"), (INK_SOFT, (0, (4, 2)), "s"))], ["Hopper", "Walker2d"],
             loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=2.2)
    panel(figure, a, "a", dx=-12.5, dy=2.2)
    panel(figure, b, "b", dx=-13, dy=2.2)
    panel(figure, c, "c", dx=-13, dy=0.2)
    save(figure, "fig3_cost")


# --------------------------------------------------------------------------- Fig. 4
def fig4_robots() -> None:
    figure = plt.figure(figsize=(FULL_WIDTH, 66 * MM))
    a = axes(figure, 13, 11, 56, 34)

    def share(robot, method):
        return {key: RESULTS[robot, "average", method][f"share_of_true_{key}"] for key in ("mean", "ci95_low", "ci95_high")}

    grouped(a, list(ROBOTS), share, width=0.2)
    a.axhline(100, color=INK, linewidth=1.3, zorder=2)
    for group, robot in enumerate(ROBOTS):
        for index, (method, _, color) in enumerate(METHODS):
            a.bar(group + (index - 1.5) * 0.215, 15, width=0.2, color=color, linewidth=0, zorder=5)  # plain ground for the number
            a.text(group + (index - 1.5) * 0.215, 3, f"{share(robot, method)['mean']:.0f}", ha="center", va="bottom", fontsize=TICK,
                   color="white" if method in ("oldest", "old_side") else INK, zorder=7)
    a.set(ylim=(0, 124), yticks=range(0, 101, 25), ylabel="Performance (true age = 100)")
    a.set_xticklabels(ROBOTS.values())
    a.spines["left"].set_bounds(0, 100)

    b = axes(figure, 84, 11, 75, 44)
    grouped(b, list(PATTERNS), lambda pattern, method: RESULTS["hopper", pattern, method])
    for position, pattern in enumerate(PATTERNS):
        reference_tick(b, position, RESULTS["hopper", pattern, "true"]["mean"], 0.46)
    b.set(ylim=(0, 4000), yticks=range(0, 4001, 1000), ylabel="Return on Hopper")
    b.set_xticklabels(PATTERNS.values())
    thousands(b)
    legend(figure, [*method_entries(), (reference_handle(), "True age")], 63)
    for group, robot in enumerate(ROBOTS):
        portrait(figure, robot, 13 + 56 * (group + 0.55) / 3, 45.5, 11)
    panel(figure, a, "a", dx=-12.5, dy=10)
    panel(figure, b, "b", dx=-14, dy=0)
    save(figure, "fig4_robots")


# --------------------------------------------------------------------------- Fig. 5
AGE_USED = {"averaging": ("full_hazard", "posterior_mean_age"), "old_side": ("upper_quantile", "selected_age")}


def robot(axis, path, x, height, ground, color, *, centred=False) -> None:
    """Place a simulator render with its ground line at y = 0. `height` is the size of the full square frame."""
    image = np.array(Image.open(path).convert("RGBA"))
    image[image[..., 3] == 0, :3] = [int(color[i:i + 2], 16) for i in (1, 3, 5)]  # no dark fringe after resampling
    scale = height / image.shape[0]
    rows, columns = np.nonzero(image[..., 3])
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    middle = (left + right) / 2 if centred else image.shape[1] / 2
    axis.imshow(image[top:bottom, left:right], interpolation="lanczos", zorder=3, extent=(
        x + (left - middle) * scale, x + (right - middle) * scale, (ground - bottom) * scale, (ground - top) * scale))


def fig5_episode() -> None:
    """One replayed run, fixed by rank before any pose was seen: ages used, then the poses before the first fall."""
    episode = json.loads((ASSETS / "assets_manifest.json").read_text(encoding="utf-8"))["qualitative"]
    steps, last = episode["shared_steps"], episode["lengths"]
    height, row, gap, pitch = 50, 17, 2, 9.4
    strip_left, strip_width, fall = 79.5, 80.5, 74.3
    figure = plt.figure(figsize=(FULL_WIDTH, height * MM))
    trace = read("qualitative_hopper_ood_changepoint.csv")
    rules = [entry for entry in METHODS if entry[0] in AGE_USED]
    for index, (method, name, color) in enumerate(rules):
        code, column = AGE_USED[method]
        bottom = 9.5 + (len(rules) - 1 - index) * (row + gap)
        lines = [line for line in trace if line["method"] == code]
        step = np.array([int(line["step"]) for line in lines])
        error = np.array([float(line[column]) - int(line["true_age"]) for line in lines])
        a = axes(figure, 27.5, bottom, 46.5, row)
        a.bar(step, error, width=1.0, color=color, linewidth=0, zorder=3)
        a.axhline(0, color=INK, linewidth=0.6, zorder=4)
        a.axvline(250, color=INK_SOFT, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
        a.set(xlim=(230, steps[-1]), ylim=(-8.5, 8.5), xticks=(250, 350, 450, 550, 650), yticks=(-6, 0, 6))
        a.set_yticklabels(["\N{MINUS SIGN}6", "0", "+6"])
        a.set_ylabel("Age error\n(steps)", fontsize=TICK)
        figure.text(0, (bottom + row / 2) / height, name.replace(" (ours)", "\n(ours)"), ha="left", va="center", fontsize=LABEL, fontweight="bold")

        b = axes(figure, strip_left, bottom, strip_width, row)
        for place, moment in enumerate(steps):
            robot(b, ASSETS / "qualitative" / f"{code}_{moment:04}.png", pitch * (place + 0.5), row, episode["ground_row"], color)
        fallen = ASSETS / "qualitative" / f"{code}_{episode['fall_steps'][code]:04}_fall.png"
        robot(b, fallen, fall, row, episode["ground_row"], color, centred=True)
        b.text(fall, 9.6, f"step {last[code]}", ha="center", va="center", fontsize=LABEL)
        for left, right in ((0, pitch * len(steps)), (fall - 5.6, fall + 5.6)):
            b.plot([left, right], [0, 0], color="#9aa1ab", linewidth=0.7, zorder=1)
        b.set(xlim=(0, strip_width), ylim=(-0.06 * row, 0.94 * row), aspect="auto")
        b.axis("off")
        if index == 0:
            a.text(steps[-1], 8.2, "too old", ha="right", va="top", fontsize=TICK)
            a.text(steps[-1], -8.2, "too new", ha="right", va="bottom", fontsize=TICK)
            a.text(250, 9.2, "delay jump", ha="center", va="bottom", fontsize=TICK)
            b.text(pitch * len(steps) / 2, 17.4, "Last 60 steps before the averaging robot falls", ha="center", va="bottom", fontsize=LABEL)
            b.text(fall, 17.4, "Fall", ha="center", va="bottom", fontsize=LABEL)
            panel(figure, a, "a", dx=-27.3, dy=0.8)
            panel(figure, b, "b", dx=-2, dy=0.8)
            a.set_xticklabels([])
        else:
            a.set_xlabel("Control step")
            for place, moment in enumerate(steps):
                b.text(pitch * (place + 0.5), -2.2, f"{moment}", ha="center", va="top", fontsize=TICK)
    figure.text((strip_left + pitch * len(steps) / 2) / 160, 2.35 / height, "Control step", ha="center", va="center", fontsize=LABEL)
    save(figure, "fig5_episode")


# --------------------------------------------------------------------------- Fig. 6
def fig6_networks() -> None:
    figure = plt.figure(figsize=(FULL_WIDTH, 53 * MM))
    for letter, left, block, suffix, title in (("a", 13, "networks_recorded", "native", "Delays as recorded"),
                                               ("b", 92, "networks_x4", "x4", "Delays stretched fourfold")):
        axis = axes(figure, left, 9, 67, 32)
        grouped(axis, list(NETWORKS), lambda name, method, b=block, s=suffix: RESULTS[b, f"{name}_{s}", method])
        axis.set(ylim=(0, 4000), yticks=range(0, 4001, 1000))
        axis.set_xticklabels(NETWORKS.values())
        axis.set_title(title, pad=4)
        thousands(axis)
        if letter == "a":
            axis.set_ylabel("Return on Hopper")
        panel(figure, axis, letter, dx=-12.5 if letter == "a" else -8.5, dy=1)
    legend(figure, method_entries(), 50.5)
    save(figure, "fig6_networks")


# --------------------------------------------------------------------------- Fig. 7
def fig7_ablation() -> None:
    alpha = "\N{GREEK SMALL LETTER ALPHA}"
    figure = plt.figure(figsize=(FULL_WIDTH, 55 * MM))
    a = axes(figure, 21, 9.5, 30, 38)
    stages = (("averaging", "Averaging", AVERAGING), ("averaging_short", "+ shorter\nmemory", AVERAGING_TINT),
              ("likely", "+ one age,\nmost likely", AVERAGING_TINT), ("old_side", "+ on the old\nside (ours)", OLD_SIDE))
    for position, (method, _, color) in enumerate(stages):
        row = RESULTS["hopper", "average", method]
        bars(a, [position], [row], 0.62, color, horizontal=True)
        a.text(120, position, f"{row['mean']:,.0f}", va="center", ha="left", fontsize=TICK, color="white" if method == "old_side" else INK, zorder=7)
    a.axvline(RESULTS["hopper", "average", "true"]["mean"], color=INK, linewidth=1.3, zorder=2)
    a.text(RESULTS["hopper", "average", "true"]["mean"], -0.6, "True age", ha="center", va="bottom", fontsize=TICK)
    a.set(xlim=(0, 3600), ylim=(3.5, -0.5), xticks=(0, 1500, 3000), yticks=range(4), xlabel="Return")
    a.set_yticklabels([name for _, name, _ in stages])
    a.tick_params(axis="y", length=0)
    a.grid(axis="x")
    thousands(a, "x")

    # One rule and one estimator: only the lean changes from left to right.
    sweep, lines = read("lean_sweep.csv"), []
    accuracy, control = axes(figure, 68, 30, 36, 17.5), axes(figure, 68, 9.5, 36, 17.5)
    for tau, name, color, dash, marker in (("8", "short", "#8b939e", (0, (4, 2)), "s"), ("12", "medium", OLD_SIDE, "-", "o"),
                                           ("48", "long", INK, (0, (1, 1.4)), "D")):
        line = sorted((row for row in sweep if row["memory_tau"] == tau), key=lambda row: float(row["alpha"]))
        for axis, column in ((accuracy, "exact_percent"), (control, "mean")):
            drawn, = axis.plot([float(row["alpha"]) for row in line], [float(row[column]) for row in line], color=color, linestyle=dash, marker=marker,
                               markersize=3.8, linewidth=1.3, markeredgecolor="white", markeredgewidth=0.5, zorder=5 if tau == "12" else 4)
        lines.append((drawn, name))
    accuracy.set(ylim=(45, 80), yticks=(50, 60, 70, 80), ylabel="Exact age (%)")
    control.set(ylim=(2450, 3100), yticks=(2600, 2800, 3000), ylabel="Return", xlabel=f"Lean {alpha}")
    for axis in (accuracy, control):
        axis.set(xlim=(0.57, 1.03), xticks=(0.6, 0.75, 0.9, 1.0))
        axis.grid(axis="y")
        axis.yaxis.set_label_coords(-0.27, 0.5)
    accuracy.set_xticklabels([])
    control.set_xticklabels(["0.6", "0.75", "0.9", "1"])
    thousands(control)
    legend(figure, lines, 52.3, x=81.5 / 160, handlelength=1.9, columnspacing=0.9, fontsize=TICK)

    c = axes(figure, 116, 9.5, 43, 38)
    rows, pitch = read("computed_lean.csv"), 0.4
    for offset, rule, color in ((-pitch / 2, "computed", OLD_SIDE_TINT), (pitch / 2, "old_side", OLD_SIDE)):
        bars(c, np.arange(len(rows)) + offset, [{key: row[f"{rule}_gain_percent_{key}"] for key in ("mean", "ci95_low", "ci95_high")} for row in rows], 0.36, color)
    c.set(xlim=(-0.5, len(rows) - 0.5), ylim=(0, 30), yticks=range(0, 31, 10), ylabel="Gain over averaging (%)")
    c.set_xticks([group + offset for group in range(len(rows)) for offset in (-pitch / 2, pitch / 2)],
                 [f"{float(value):g}" for row in rows for value in (row["computed_lean"], 0.9)])
    c.tick_params(axis="x", length=0)
    c.text(-0.62, -0.0757, alpha, transform=c.get_xaxis_transform(), ha="center", va="baseline", fontsize=TICK)
    for group, row in enumerate(rows):
        c.text(group, -0.135, ROBOTS[row["robot"]], transform=c.get_xaxis_transform(), ha="center", va="top", fontsize=TICK)
    c.grid(axis="y")
    legend(figure, [(swatch(OLD_SIDE_TINT), f"{alpha} from the costs"), (swatch(OLD_SIDE), f"{alpha} = 0.9")], 52.3, x=137.5 / 160, columnspacing=1.0, fontsize=TICK)
    panel(figure, a, "a", dx=-20.5, dy=3)
    panel(figure, accuracy, "b", dx=-13, dy=3)
    panel(figure, c, "c", dx=-8.8, dy=3)
    save(figure, "fig7_ablation")


FIGURE_FUNCTIONS = {"fig3": fig3_cost, "fig4": fig4_robots, "fig5": fig5_episode, "fig6": fig6_networks, "fig7": fig7_ablation}

if __name__ == "__main__":
    use_style()
    for name in sys.argv[1:] or FIGURE_FUNCTIONS:
        FIGURE_FUNCTIONS[name]()
