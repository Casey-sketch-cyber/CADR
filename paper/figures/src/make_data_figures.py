"""Draw the data figures of the manuscript. Every value is read from a result file.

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
    COLUMN_WIDTH, DIRECT, FIGURES, FULL_WIDTH, IN_ORDER, INK, INK_SOFT, LABEL, MM, POST_AVG,
    POST_AVG_TINT, TICK, UQ, UQ_TINT, bars, panel, save, swatch, use_style,
)

RESULTS = FIGURES.parents[1] / "results" / "revision"
TABLES = FIGURES / "source_tables"
ASSETS = FIGURES / "assets"
NUMERIC = ("mean", "ci95_low", "ci95_high")

STOCHASTIC = {
    "iid_in_support": "IID in-support", "markov_switching": "Markov switching",
    "changepoint_in_support": "Changepoint (in)", "drifting_to_long_delay": "Drifting delay",
    "ood_support_shift": "OOD support shift", "ood_changepoint": "OOD changepoint",
}
PRIORITY = ("markov_switching", "drifting_to_long_delay", "ood_support_shift", "ood_changepoint")
METHODS = (
    ("direct", "Direct", DIRECT), ("full_hazard", "Post-Avg", POST_AVG),
    ("in_order_age", "In-Order", IN_ORDER), ("upper_quantile", "UQ (ours)", UQ),
)


TOO_OLD, TOO_YOUNG = "#d7dbe0", INK


def read(path, **where) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if all(row[key] == value for key, value in where.items())]
    if not rows:
        raise ValueError(f"no rows in {path.name} for {where}")
    for row in rows:
        for key in NUMERIC:
            if row.get(key) not in (None, ""):
                row[key] = float(row[key])
    return rows


def one(path, **where) -> dict:
    (row,) = read(path, **where)
    return row


def axes(figure, left, bottom, width, height, **options):
    """Axes placed in millimetres from the lower-left corner of the figure."""
    total_width, total_height = (size / MM for size in figure.get_size_inches())
    return figure.add_axes((left / total_width, bottom / total_height, width / total_width, height / total_height), **options)


def legend(figure, entries, y, *, x=0.5, **options) -> None:
    handles, labels = zip(*entries, strict=True)
    height = figure.get_size_inches()[1] / MM
    figure.legend(handles, labels, loc="center", bbox_to_anchor=(x, y / height), ncol=len(entries), **options)


def oracle_tick(axis, position, value, half_width) -> None:
    axis.plot([position - half_width, position + half_width], [value, value], color=INK, linewidth=1.3,
              solid_capstyle="butt", zorder=6)


def oracle_handle():
    return plt.Line2D([], [], color=INK, linewidth=1.3)


def line_legend(axis, styles) -> None:
    handles = [plt.Line2D([], [], color=color, linestyle=dash, marker=marker, markersize=4, linewidth=1.3,
                          markeredgecolor="white", markeredgewidth=0.5) for _, _, color, dash, marker in styles]
    axis.legend(handles, [label for _, label, *_ in styles], loc="upper center", bbox_to_anchor=(0.5, 1.2),
                ncol=2, handlelength=2.2)


def thousands(axis, which="y") -> None:
    target = axis.yaxis if which == "y" else axis.xaxis
    target.set_major_formatter(lambda value, _: f"{value:,.0f}".replace("-", "\N{MINUS SIGN}"))


# --------------------------------------------------------------------------- Fig. 2
def fig2_mechanisms() -> None:
    figure = plt.figure(figsize=(FULL_WIDTH, 114 * MM))
    order = list(STOCHASTIC)
    y = np.arange(len(order))
    height = 0.36

    hits = {row["scenario"]: row for row in read(TABLES / "age_hit_rate.csv")}
    a = axes(figure, 27, 62.5, 50, 41)
    for shift, method, color in ((-0.2, "in_order", IN_ORDER), (0.2, "posterior_mode", POST_AVG)):
        exact, old, young = (np.array([100 * float(hits[scene][f"{method}_{part}"]) for scene in order]) for part in ("hit", "over", "under"))
        a.barh(y + shift, exact, height=height, color=color, linewidth=0, zorder=3)
        a.barh(y + shift, old, left=exact, height=height, color=TOO_OLD, linewidth=0, zorder=3)
        a.barh(y + shift, young, left=exact + old, height=height, color=TOO_YOUNG, linewidth=0, zorder=3)
        for position, value in zip(y + shift, exact, strict=True):
            a.text(value - 1.5, position, f"{value:.0f}", va="center_baseline", ha="right", fontsize=TICK, zorder=5)
    a.set(xlim=(0, 100), ylim=(len(order) - 0.45, -0.55), yticks=y, xlabel="Share of observation changes (%)")
    a.set_yticklabels(STOCHASTIC.values())
    a.tick_params(axis="y", length=0)
    a.legend([swatch(IN_ORDER), swatch(TOO_OLD), swatch(POST_AVG), swatch(TOO_YOUNG)],
             ["In-Order, exact age", "Age too old", "Posterior mode, exact age", "Age too young"],
             loc="lower center", bbox_to_anchor=(0.4, 1.02), ncol=2, columnspacing=1.0, labelspacing=0.3, fontsize=TICK)

    b = axes(figure, 90, 62.5, 48, 41)
    absolute = RESULTS / "T6" / "absolute_hopper.csv"
    for shift, method, color in ((-0.2, "in_order_age", IN_ORDER), (0.2, "full_hazard", POST_AVG)):
        rows = [one(absolute, scenario=scene, method=method, endpoint="raw_return", seed_count="5") for scene in order]
        rows = [{**row, "mean": float(row["score"])} for row in rows]
        bars(b, y + shift, rows, height, color, horizontal=True)
    b.set(xlim=(0, 4000), ylim=a.get_ylim(), yticks=y, xlabel="Closed-loop return")
    b.set_yticklabels([])
    b.tick_params(axis="y", length=0)
    b.grid(axis="x")
    thousands(b, "x")
    transform = b.get_yaxis_transform()
    b.legend([swatch(IN_ORDER), swatch(POST_AVG)], ["In-Order", "Post-Avg"], loc="lower center",
             bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=TICK)
    b.text(1.19, -0.95, "Paired gap", transform=transform, ha="center", va="center", fontsize=TICK)
    for position, scene in zip(y, order, strict=True):
        row = one(RESULTS / "T6" / "paired_hopper.csv", scenario=scene, contrast="hazard_vs_in_order", endpoint="raw_return")
        clear = row["ci95_low"] > 0 or row["ci95_high"] < 0
        text = f"{float(row['delta']):+,.1f}".replace("-", "\N{MINUS SIGN}")
        b.text(1.19, position, text, transform=transform, ha="center", va="center", fontsize=TICK,
               fontweight="bold" if clear else "normal", color=INK if clear else INK_SOFT)

    c = axes(figure, 27, 11, 50, 32)
    c.axvspan(-2.4, 0, color="#f3f4f6", linewidth=0, zorder=0)
    styles = (("fixed_delay_2", "Fixed delay 2", INK, "-", "o"), ("drifting_to_long_delay", "Drifting delay", INK_SOFT, (0, (4, 2)), "s"))
    for scene, label, color, dash, marker in styles:
        rows = sorted(read(TABLES / "age_offset_curve.csv", scenario=scene), key=lambda row: int(row["offset"]))
        x = [int(row["offset"]) for row in rows]
        means = np.array([row["mean"] for row in rows])
        error = [means - [row["ci95_low"] for row in rows], np.array([row["ci95_high"] for row in rows]) - means]
        c.errorbar(x, means, yerr=error, color=color, linestyle=dash, marker=marker, markersize=3.8, linewidth=1.3,
                   elinewidth=0.7, capsize=1.5, capthick=0.7, label=label, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
    c.set(xlim=(-2.4, 2.4), ylim=(0, 4600), xticks=range(-2, 3), yticks=range(0, 4001, 1000),
          xlabel="Age offset (steps)", ylabel="Closed-loop return")
    c.set_xticklabels(["\N{MINUS SIGN}2", "\N{MINUS SIGN}1", "0", "+1", "+2"])
    c.text(-1.2, 4500, "age too young", ha="center", va="top", fontsize=TICK)
    c.text(1.2, 4500, "age too old", ha="center", va="top", fontsize=TICK)
    c.grid(axis="y")
    thousands(c)
    line_legend(c, styles)

    d = axes(figure, 94, 11, 62, 32)
    sweep = read(TABLES / "forgetting_sweep.csv")
    styles = (("ood_changepoint", "After changepoint", INK, "-", "o"), ("iid_in_support", "Stationary delay", INK_SOFT, (0, (4, 2)), "s"))
    for scene, label, color, dash, marker in styles:
        rows = sorted((row for row in sweep if row["scenario"] == scene), key=lambda row: int(row["tau"]))
        values = [100 * float(row["posterior_mode_hit"]) for row in rows]
        d.plot(range(len(rows)), values, color=color, linestyle=dash, marker=marker, markersize=4.2, linewidth=1.3,
               label=label, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        for index, value in enumerate(values):
            below = scene == "ood_changepoint"
            d.annotate(f"{value:.0f}", (index, value), (0, -5 if below else 5), textcoords="offset points",
                       ha="center", va="top" if below else "bottom", fontsize=TICK)
    d.set(xlim=(-0.4, 3.4), ylim=(0, 105), xticks=range(4), yticks=range(0, 101, 25),
          xlabel="Forgetting constant \N{GREEK SMALL LETTER TAU} (steps)", ylabel="Exact-age hit rate (%)")
    d.set_xticklabels(["8", "12", "24", "48"])
    d.grid(axis="y")
    line_legend(d, styles)

    panel(figure, a, "a", dx=-26, dy=1)
    panel(figure, b, "b", dx=-7, dy=1)
    panel(figure, c, "c", dx=-26, dy=2)
    panel(figure, d, "d", dx=-12, dy=2)
    save(figure, "fig2_mechanisms")


# --------------------------------------------------------------------------- Fig. 3
def fig3_ood_diag() -> None:
    figure = plt.figure(figsize=(COLUMN_WIDTH, 88 * MM))
    source = RESULTS / "E2" / "dm4prime" / "open_loop_mse.csv"
    groups = (
        ("fixed_delay_16", "early_termination_last32", "Delay 16, before a fall", INK, "-"),
        ("fixed_delay_8", "early_termination_last32", "Delay 8, before a fall", INK, (0, (4, 1.6))),
        ("fixed_delay_16", "full", "Delay 16, all steps", "#8b939e", "-"),
        ("fixed_delay_8", "full", "Delay 8, all steps", "#8b939e", (0, (4, 1.6))),
        ("clean_delay_0", "full", "No delay", "#8b939e", (0, (1, 1.4))),
    )
    a = axes(figure, 14, 41, 60, 42)
    for scene, scope, label, color, dash in groups:
        rows = sorted(read(source, scenario=scene, scope=scope, training_seed="pooled"), key=lambda row: int(row["horizon"]))
        a.plot([int(row["horizon"]) for row in rows], [float(row["ensemble_state_mean_mse"]) for row in rows],
               color=color, linestyle=dash, linewidth=1.4, label=label, zorder=3)
    a.set(xlim=(1, 16), ylim=(0, 0.14), xticks=(1, 4, 8, 12, 16), yticks=(0, 0.05, 0.10),
          xlabel="Prediction horizon (steps)", ylabel="Normalized state MSE")
    a.grid(axis="y")
    a.legend(loc="upper left", bbox_to_anchor=(0.02, 1.04), handlelength=2.4, labelspacing=0.25, fontsize=TICK)

    b = axes(figure, 34, 9, 40, 20)
    norms = [float(one(RESULTS / "E2" / "dm4prime" / "step_metrics.csv", scenario=scene, scope=scope, training_seed="pooled")["state_z_l2_p95"])
             for scene, scope, *_ in groups]
    y = np.arange(len(groups))
    b.barh(y, norms, height=0.62, color=[color for *_, color, _ in groups], linewidth=0, zorder=3)
    for position, value in zip(y, norms, strict=True):
        b.text(value + 0.12, position, f"{value:.1f}", va="center", fontsize=TICK)
    b.set(xlim=(0, 8), ylim=(4.5, -0.5), yticks=y, xlabel="State norm (95th percentile)")
    b.set_yticklabels([label for _, _, label, _, _ in groups])
    b.tick_params(axis="y", length=0)
    b.grid(axis="x")
    panel(figure, a, "a", dx=-13.5)
    panel(figure, b, "b", dx=-33.5)
    save(figure, "fig3_ood_diag")


# --------------------------------------------------------------------------- Fig. 4
def grouped(axis, groups, lookup, *, width=0.2, oracle=None) -> None:
    for index, (method, _, color) in enumerate(METHODS):
        positions = np.arange(len(groups)) + (index - 1.5) * (width + 0.015)
        bars(axis, positions, [lookup(group, method) for group in groups], width, color)
    if oracle:
        for position, group in enumerate(groups):
            oracle_tick(axis, position, oracle(group), 2 * width + 0.06)
    axis.set_xlim(-0.55, len(groups) - 0.45)
    axis.set_xticks(range(len(groups)))
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="y")
    thousands(axis)


def fig4_hopper_holdout() -> None:
    figure = plt.figure(figsize=(FULL_WIDTH, 68 * MM))
    source = RESULTS / "E3" / "absolute.csv"
    tau = {"direct": "48", "full_hazard": "48", "in_order_age": "48", "upper_quantile": "12"}
    a = axes(figure, 13, 11, 91, 44)
    grouped(a, list(STOCHASTIC), lambda scene, method: one(source, scenario=scene, method=method, tau=tau[method]),
            oracle=lambda scene: one(source, scenario=scene, method="cadr_oracle_age")["mean"])
    a.set(ylim=(0, 4000), yticks=range(0, 4001, 1000), ylabel="Closed-loop return")
    a.set_xticklabels([
        "IID\nin-support", "Markov\nswitching*", "Changepoint\n(in)", "Drifting\ndelay*", "OOD support\nshift*", "OOD\nchangepoint*",
    ])

    b = axes(figure, 118, 11, 41, 44)
    stages = (("Post-Avg(48)", POST_AVG), ("Post-Avg(12)", POST_AVG_TINT), ("MAP(12)", UQ_TINT), ("UQ(12, 0.90)", UQ))
    for position, group in enumerate(("fixed_4_8_16", "stochastic_six")):
        for index, (stage, color) in enumerate(stages):
            bars(b, [position + (index - 1.5) * 0.215], [one(TABLES / "ablation_pooled.csv", group=group, stage=stage)], 0.2, color)
    b.set(xlim=(-0.55, 1.55), ylim=(0, 4000), yticks=range(0, 4001, 1000), xticks=(0, 1))
    b.set_xticklabels(["Fixed delays\n4, 8, 16", "Six stochastic\nregimes"])
    b.tick_params(axis="x", length=0)
    b.grid(axis="y")
    thousands(b)
    b.legend([swatch(color) for _, color in stages], [name for name, _ in stages], loc="lower right",
             bbox_to_anchor=(1.02, 1.05), ncol=2, columnspacing=1.0, labelspacing=0.3, fontsize=TICK)
    legend(figure, [(swatch(color), name) for _, name, color in METHODS] + [(oracle_handle(), "Oracle-Age")], 60.5, x=0.345, columnspacing=1.1)
    panel(figure, a, "a", dx=-12.5, dy=4)
    panel(figure, b, "b", dx=-11.5, dy=4)
    save(figure, "fig4_hopper_holdout")


# --------------------------------------------------------------------------- Fig. 5
AGE_USED = {"full_hazard": "posterior_mean_age", "in_order_age": "selected_age", "upper_quantile": "selected_age"}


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
    """One replayed episode, fixed by rank before any pose was seen: ages used, then the poses before the first fall."""
    episode = json.loads((ASSETS / "assets_manifest.json").read_text(encoding="utf-8"))["qualitative"]
    steps, last = episode["shared_steps"], episode["lengths"]
    height, row, gap, pitch = 66, 16, 2, 9.4
    strip_left, strip_width, fall = 79.5, 80.5, 74.3
    figure = plt.figure(figsize=(FULL_WIDTH, height * MM))
    for index, (method, name, color) in enumerate(METHODS[1:]):
        bottom = 9.5 + (2 - index) * (row + gap)
        trace = read(TABLES / "qualitative_hopper_ood_changepoint.csv", method=method)
        step = np.array([int(line["step"]) for line in trace])
        error = np.array([float(line[AGE_USED[method]]) - int(line["true_age"]) for line in trace])
        a = axes(figure, 26, bottom, 48, row)
        a.bar(step, error, width=1.0, color=color, linewidth=0, zorder=3)
        a.axhline(0, color=INK, linewidth=0.6, zorder=4)
        a.axvline(250, color=INK_SOFT, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
        a.set(xlim=(230, steps[-1]), ylim=(-8.5, 8.5), xticks=(250, 350, 450, 550, 650), yticks=(-6, 0, 6))
        a.set_yticklabels(["\N{MINUS SIGN}6", "0", "+6"])
        figure.text(0, (bottom + row / 2) / height, name, ha="left", va="center", fontsize=LABEL, fontweight="bold")

        b = axes(figure, strip_left, bottom, strip_width, row)
        for column, moment in enumerate(steps):
            robot(b, ASSETS / "qualitative" / f"{method}_{moment:04}.png", pitch * (column + 0.5), row, episode["ground_row"], color)
        fallen = ASSETS / "qualitative" / f"{method}_{episode['fall_steps'][method]:04}_fall.png"
        robot(b, fallen, fall, row, episode["ground_row"], color, centred=True)
        b.text(fall, 9.6, f"step {last[method]}", ha="center", va="center", fontsize=LABEL)
        for left, right in ((0, pitch * len(steps)), (fall - 5.6, fall + 5.6)):
            b.plot([left, right], [0, 0], color="#9aa1ab", linewidth=0.7, zorder=1)
        b.set(xlim=(0, strip_width), ylim=(-0.06 * row, 0.94 * row), aspect="auto")
        b.axis("off")
        if index == 0:
            a.text(steps[-1], 8.2, "too old", ha="right", va="top", fontsize=TICK)
            a.text(steps[-1], -8.2, "too young", ha="right", va="bottom", fontsize=TICK)
            a.text(250, 9.2, "delay jump", ha="center", va="bottom", fontsize=TICK)
            b.text(pitch * len(steps) / 2, 16.4, "Last 60 steps before the first fall", ha="center", va="bottom", fontsize=LABEL)
            b.text(fall, 16.4, "Fall", ha="center", va="bottom", fontsize=LABEL)
            panel(figure, a, "a", dx=-25.8, dy=0.8)
            panel(figure, b, "b", dx=-2, dy=0.8)
        if index == 1:
            a.set_ylabel("Age error (steps)")
        if index == 2:
            a.set_xlabel("Control step")
            for column, moment in enumerate(steps):
                b.text(pitch * (column + 0.5), -2.2, f"{moment}", ha="center", va="top", fontsize=TICK)
        else:
            a.set_xticklabels([])
    figure.text((strip_left + pitch * len(steps) / 2) / 160, 2.35 / height, "Control step", ha="center", va="center", fontsize=LABEL)
    save(figure, "fig5_episode")


# --------------------------------------------------------------------------- Fig. 6
TRACES = {"wifi_gateway": "WiFi\ngateway", "wifi_internet": "WiFi\ninternet", "5g_tmobile": "5G\nT-Mobile",
          "5g_atnt": "5G\nAT&T", "5g_verizon": "5G\nVerizon"}
SHORT = {"markov_switching": "Markov", "drifting_to_long_delay": "Drift", "ood_drifting": "Drift",
         "ood_support_shift": "OOD\nshift", "ood_changepoint": "OOD\nchange"}


def portrait(axis, task, *, height) -> None:
    """A simulator render of the task to the left of the panel title, `height` millimetres tall. Not to one scale."""
    image = np.array(Image.open(ASSETS / "portraits" / f"{task}.png").convert("RGBA"))
    rows, columns = np.nonzero(image[..., 3])
    image = image[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    if task != "stackcube":
        image[image[..., 3] == 0, :3] = [int(INK_SOFT[i:i + 2], 16) for i in (1, 3, 5)]
    figure, width = axis.figure, height * image.shape[1] / image.shape[0]
    title = axis.title.get_window_extent().transformed(figure.dpi_scale_trans.inverted())
    inset = axes(figure, title.x0 / MM - 2 - width, title.y0 / MM - 0.4, width, height)
    inset.imshow(image, interpolation="lanczos", aspect="auto")
    inset.axis("off")


def fig6_transfer() -> None:
    figure = plt.figure(figsize=(FULL_WIDTH, 110 * MM))
    traces = RESULTS / "E5" / "absolute.csv"

    def trace_row(scale):
        def lookup(trace, method):
            row = one(traces, trace=trace, scale=scale, method=method)
            return {**row, "mean": float(row["mean_raw_return"])}
        return lookup

    top = []
    for left, scale, title in ((13, "native", "Hopper, measured traces"), (91.5, "x4", "Hopper, traces scaled 4\N{MULTIPLICATION SIGN}")):
        axis = axes(figure, left, 64, 67.5, 34)
        grouped(axis, list(TRACES), trace_row(scale))
        axis.set(ylim=(0, 4000), yticks=range(0, 4001, 1000))
        axis.set_xticklabels(TRACES.values())
        axis.set_title(title, pad=4)
        top.append(axis)
    top[0].set_ylabel("Closed-loop return")

    bottom = []
    locomotion = RESULTS / "E4" / "absolute.csv"
    manipulation = RESULTS / "StackCube_v2" / "main" / "absolute.csv"
    blocks = (
        (13, 40, "Walker2d", ("markov_switching", "drifting_to_long_delay", "ood_support_shift", "ood_changepoint"),
         locomotion, {"task": "walker2d"}, (0, 7000), range(0, 6001, 2000)),
        (67, 40, "HalfCheetah", ("markov_switching", "drifting_to_long_delay", "ood_support_shift", "ood_changepoint"),
         locomotion, {"task": "halfcheetah"}, None, None),
        (124, 35, "StackCube", ("markov_switching", "ood_drifting", "ood_changepoint"),
         manipulation, {"task": "stackcube", "endpoint": "mean_success_occupancy"}, (0, 35), range(0, 31, 10)),
    )
    for left, width, title, scenes, source, where, limits, ticks in blocks:
        axis = axes(figure, left, 9, width, 34)
        grouped(axis, scenes, lambda scene, method, s=source, w=where: one(s, scenario=scene, method=method, **w),
                oracle=lambda scene, s=source, w=where: one(s, scenario=scene, method="cadr_oracle_age", **w)["mean"])
        if limits:
            axis.set(ylim=limits, yticks=ticks)
        axis.set_xticklabels([SHORT[scene] for scene in scenes])
        axis.set_title(title, pad=4)
        axis.axhline(0, color="#9aa1ab", linewidth=0.6, zorder=2)
        bottom.append(axis)
    bottom[0].set_ylabel("Closed-loop return")
    bottom[2].set_ylabel("Success occupancy (pp)")
    legend(figure, [(swatch(color), name) for _, name, color in METHODS] + [(oracle_handle(), "Oracle-Age (c\N{EN DASH}e)")], 108.2)
    for axis, letter in zip(top + bottom, "abcde", strict=True):
        panel(figure, axis, letter, dx=-12.5 if letter in "ac" else -8, dy=1)
    figure.canvas.draw()  # places the titles
    for axis, task, size in ((top[0], "hopper", 8), (bottom[0], "walker2d", 8), (bottom[1], "halfcheetah", 5.5), (bottom[2], "stackcube", 7.5)):
        portrait(axis, task, height=size)
    save(figure, "fig6_transfer")


# --------------------------------------------------------------------------- Fig. 7
def fig7_calibration() -> None:
    figure = plt.figure(figsize=(FULL_WIDTH, 55 * MM))
    costs = {}
    for task in ("halfcheetah", "walker2d", "hopper"):
        row = one(RESULTS / "E6" / "calibration" / "costs.csv", task=task, scenario="equal_weight_mean")
        costs[task] = float(row["under_cost"]), float(row["over_cost"])
    scenes = read(RESULTS / "StackCube_v2" / "e6" / "calibration" / "scene_costs.csv")
    costs["stackcube"] = tuple(
        float(np.mean([float(row["cost_pp"]) for row in scenes if row["direction"] == direction])) for direction in ("under", "over")
    )
    names = {"halfcheetah": "HalfCheetah", "stackcube": "StackCube", "walker2d": "Walker2d", "hopper": "Hopper"}
    a = axes(figure, 20, 11, 42, 34)
    for position, task in enumerate(names):
        under, over = costs[task]
        share = 100 * under / (under + over)
        a.barh(position, share, height=0.58, color=INK_SOFT, linewidth=0, zorder=3)
        a.barh(position, 100 - share - 0.8, left=share + 0.8, height=0.58, color="#d7dbe0", linewidth=0, zorder=3)
        alpha = np.floor(20 * min(0.95, max(0.10, share / 100)) + 0.5) / 20
        a.text(103, position, f"{alpha:.2f}", va="center", ha="left", fontsize=TICK, fontweight="bold")
    a.text(107.5, -0.82, r"$\hat{\alpha}$", va="center", ha="center", fontsize=LABEL + 1)
    a.axvline(50, color=INK, linewidth=0.7, linestyle=(0, (3, 2)), zorder=5)
    a.set(xlim=(0, 100), ylim=(3.5, -0.5), yticks=range(4), xticks=(0, 50, 100), xlabel="Share of one-step cost (%)")
    a.set_yticklabels(names.values())
    a.tick_params(axis="y", length=0)
    a.legend([swatch(INK_SOFT), swatch("#d7dbe0")], ["Underestimation", "Overestimation"], loc="lower center",
             bbox_to_anchor=(0.38, 1.1), ncol=2, columnspacing=1.0, fontsize=TICK)

    pooled = RESULTS / "E6" / "holdout" / "pooled.csv"
    manipulation = RESULTS / "StackCube_v2" / "e6" / "holdout" / "pooled.csv"
    series = (("upper_quantile_090", "Fixed \N{GREEK SMALL LETTER ALPHA} = 0.90", UQ), ("upper_quantile_calibrated", r"Calibrated $\hat{\alpha}$", UQ_TINT))
    b = axes(figure, 85, 11, 45, 34)
    c = axes(figure, 146, 11, 13, 34)
    for index, (method, _, color) in enumerate(series):
        rows = [one(pooled, task=task, method=method, baseline="full_hazard_48") for task in ("halfcheetah", "walker2d", "hopper")]
        bars(b, np.arange(3) + (index - 0.5) * 0.34, rows, 0.32, color)
        bars(c, [(index - 0.5) * 0.34], [one(manipulation, method=method, baseline="full_hazard_24")], 0.32, color)
    b.set(xlim=(-0.5, 2.5), ylim=(-800, 800), xticks=range(3), yticks=range(-800, 801, 400), ylabel="Return gain over Post-Avg")
    b.set_xticklabels(["HalfCheetah", "Walker2d", "Hopper"])
    c.set(xlim=(-0.5, 0.5), ylim=(-10, 10), xticks=(0,), yticks=range(-10, 11, 5), ylabel="Occupancy gain (pp)")
    c.set_xticklabels(["StackCube"])
    for axis in (b, c):
        axis.axhline(0, color=INK, linewidth=0.7, zorder=5)
        axis.tick_params(axis="x", length=0)
        axis.grid(axis="y")
        thousands(axis)
    legend(figure, [(swatch(color), name) for _, name, color in series], 50.8, x=0.675, columnspacing=1.0)
    panel(figure, a, "a", dx=-19.5, dy=4)
    panel(figure, b, "b", dx=-13, dy=4)
    panel(figure, c, "c", dx=-10, dy=4)
    save(figure, "fig7_calibration")


FIGURE_FUNCTIONS = {
    "fig2": fig2_mechanisms, "fig3": fig3_ood_diag, "fig4": fig4_hopper_holdout,
    "fig5": fig5_episode, "fig6": fig6_transfer, "fig7": fig7_calibration,
}

if __name__ == "__main__":
    use_style()
    for name in sys.argv[1:] or FIGURE_FUNCTIONS:
        FIGURE_FUNCTIONS[name]()
