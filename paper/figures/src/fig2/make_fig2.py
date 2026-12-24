#!/usr/bin/env python3
"""Figure 2 (schematic for Section 3.1): why the age of an observation is hidden.

Every number comes from source_tables/timing_example.csv, a made-up example run through the project's own delay channel
and age rules. The robot is the StackCube render. Uses the drawing helpers of Fig. 1; build_fig2.py runs the whole chain.

    FIGGENIE=<path to skills/figgenie-paper-diagram> python make_fig2.py <output directory>   # writes fig.svg and spec.json
"""
import csv
import json
import sys
from pathlib import Path

from PIL import Image

FIGURES = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FIGURES / "src" / "fig1"))
import make_fig1 as helpers  # noqa: E402
from make_fig1 import BODY, FONT, GROUND, INK, RULE, SOFT, STACK, TITLE, edge, node, note, picture, text  # noqa: E402

IN_ORDER, HELD = "#1f9680", "#e4e7eb"
W, H = 454, 162
STEP, FIRST = 25.5, {"a": 81, "b": 288}  # distance between control steps, first step of each panel
TOP, BOTTOM, BOX, RADIUS = 42, 116, 13, 6.3  # row of packets, top of the server boxes, box side, packet radius
AGES, STEPS = BOTTOM + BOX + 12, BOTTOM + BOX + 27

CAPTION = (
    "Why the age of an observation is hidden. Packets carry no time stamp; the numbers are for the reader. (a) Packet 4 "
    "overtakes packets 2 and 3, so the observation that arrives at step 6 is two steps old. (b) The server sees only that "
    "the observation has changed. It can be any packet newer than the latest acknowledged one, and in-order arrival "
    "assumes the oldest of these.")


def read_example():
    with (FIGURES / "source_tables" / "timing_example.csv").open(encoding="utf-8", newline="") as handle:
        return [{key: int(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def packet(cx, label, fill="#ffffff", stroke=SOFT, ink=INK):
    return (f'<circle cx="{cx:.2f}" cy="{TOP}" r="{RADIUS}" fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>'
            + text(cx, TOP + 2.85, str(label), BODY, ink, anchor="middle"))


def box(cx, label, fresh):
    fill, stroke, ink = ("#ffffff", INK, INK) if fresh else (HELD, "none", SOFT)
    return (f'<rect x="{cx - BOX / 2:.2f}" y="{BOTTOM}" width="{BOX}" height="{BOX}" rx="2" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="0.9"/>' + text(cx, BOTTOM + BOX / 2 + 2.9, label, BODY, ink, bold=fresh, anchor="middle"))


def wifi(cx, cy):
    arcs = "".join(f'<path d="M{cx - r * 0.78:.2f} {cy - r * 0.62:.2f} A{r} {r} 0 0 1 {cx + r * 0.78:.2f} {cy - r * 0.62:.2f}" '
                   f'fill="none" stroke="{SOFT}" stroke-width="1.2" stroke-linecap="round"/>' for r in (3.4, 6.6, 9.8))
    return f'<g data-symbol="wifi">{arcs}<circle cx="{cx}" cy="{cy}" r="1.3" fill="{SOFT}"/></g>'


def server(x, y, w, h):
    unit, rows = (h - 4) / 3, []
    for index in range(3):
        top = y + index * (unit + 2)
        rows.append(f'<rect x="{x}" y="{top:.2f}" width="{w}" height="{unit:.2f}" rx="1.4" fill="{SOFT}"/>'
                    f'<circle cx="{x + 4}" cy="{top + unit / 2:.2f}" r="1.2" fill="#ffffff"/>'
                    f'<path d="M{x + w - 13} {top + unit / 2:.2f} H{x + w - 4}" fill="none" stroke="#ffffff" stroke-width="0.9" '
                    f'stroke-linecap="round"/>')
    return f'<g data-symbol="server">{"".join(rows)}</g>'


def draw_panel(key, title, rows):
    """Packets on top, observation in use below. Panel a shows the true paths, panel b what the server can tell."""
    now = len(rows) - 1
    last, x = rows[now], [FIRST[key] + STEP * step for step in range(now + 1)]
    held_before = rows[now - 1]["packet_in_use"]
    oldest = now - last["oldest_feasible_age"]
    note(f"title-{key}", f"{key} {title}",
         f'<rect x="{x[now] - 11:.2f}" y="{TOP - 11}" width="22" height="{AGES + 15 - TOP}" rx="3" fill="{GROUND}"/>'
         + text(x[0] - 7, 10, key, 9.5, INK, True) + text(x[0] + 4, 10, title, TITLE, INK, True), kind="title")

    def path(start, end_x, end_y):
        """A straight line from the rim of a packet."""
        dx, dy = end_x - x[start], end_y - TOP
        rim = (RADIUS + 0.8) / (dx * dx + dy * dy) ** 0.5
        return f"M{x[start] + dx * rim:.2f} {TOP + dy * rim:.2f} L{end_x:.2f} {end_y:.2f}"

    for sent, row in enumerate(rows):
        arrival, name = sent + row["delay_of_packet_sent"], f"{key}-{sent}"
        source, landed = f"{key}-packet-{sent}", BOTTOM - 1.5
        if sent <= held_before:  # delivered and acknowledged before the last step
            edge(name, source, f"{key}-use-{arrival}", path(sent, x[arrival], landed), color=RULE, marker="arrow-rule")
        elif key == "b":  # any of these may be the new observation
            first = sent == oldest
            edge(name, source, f"{key}-use-{now}", path(sent, x[now], landed), color=IN_ORDER if first else SOFT,
                 stroke=1.4 if first else 0.8, marker="", dash="2.4 1.8")
        elif arrival <= now:
            edge(name, source, f"{key}-use-{arrival}", path(sent, x[arrival], landed), color=INK, stroke=1.6, marker="arrow-ink")
        elif sent < now:  # still in the network
            y = TOP + (BOTTOM - TOP) * (now - sent) / row["delay_of_packet_sent"]
            edge(name, source, f"{key}-use-{now}", path(sent, x[now], y), color=RULE, marker="",
                 inner=f'<circle cx="{x[now]:.2f}" cy="{y:.2f}" r="2.1" fill="{SOFT}"/>')

    for sent in range(now + 1):
        look = {}
        if sent <= held_before:
            look = {"fill": HELD, "stroke": RULE, "ink": SOFT}
        elif key == "a" and sent == last["packet_in_use"]:
            look = {"fill": INK, "stroke": INK, "ink": "#ffffff"}
        elif key == "b" and sent == oldest:
            look = {"stroke": IN_ORDER, "ink": IN_ORDER}
        node(f"{key}-packet-{sent}", str(sent), "state", packet(x[sent], sent, **look))
    ages = []
    for step, row in enumerate(rows):
        young, old = row["youngest_feasible_age"], row["oldest_feasible_age"]
        hidden = key == "b" and young != old
        label = "?" if hidden else str(row["packet_in_use"])
        node(f"{key}-use-{step}", label, "slot", box(x[step], label, step == 0 or row["observation_changed"] == 1))
        age = f"{young}\u2013{old}" if hidden else str(row["true_age"])
        ages.append(text(x[step], AGES, age, BODY, INK if hidden or step == now else SOFT, step == now, "middle"))
    note(f"ages-{key}", "age", "".join(ages))
    note(f"steps-{key}", "step", f'<path d="M{x[0] - 8:.2f} {STEPS - 9.5} H{x[now] + 9:.2f}" fill="none" stroke="{RULE}" stroke-width="0.8"/>'
         + "".join(text(x[step], STEPS, str(step), BODY, SOFT, anchor="middle") for step in range(now + 1)))
    return x, now, last, oldest


def two_lines(ident, x, y, first, second, fill):
    note(ident, f"{first} {second}", text(x, y, first, BODY, fill) + text(x, y + 9.5, second, BODY, fill))


def build(out):
    rows = read_example()
    # ---------------- left column: robot, network, server ----------------
    robot = Image.open(FIGURES / "assets" / "portraits" / "stackcube.png")
    robot = robot.crop(robot.getchannel("A").getbbox())
    robot.save(out / "robot.png", optimize=True)
    width = 47
    picture("robot", "robot.png", 0, 14, width, width * robot.height / robot.width)
    note("robot-label", "Robot", text(width / 2, 10, "Robot", TITLE, INK, True, "middle"), "robot")
    note("network", "network", wifi(8.5, 81.5) + text(21, 80.5, "network", BODY, SOFT))
    node("server", "Server", "external", server(5, BOTTOM - 7, 31, 26) + text(20.5, BOTTOM - 12, "Server", TITLE, INK, True, "middle"))
    for y, label in ((BOTTOM + BOX / 2 + 2.9, "in use"), (AGES, "age"), (STEPS, "step")):
        note(f"row-{label.replace(' ', '-')}", label, text(67, y, label, BODY, SOFT, anchor="end"))

    # ---------------- the same steps twice ----------------
    a, now, last, oldest = draw_panel("a", "What happens", rows)
    b, *_ = draw_panel("b", "What the server knows at each step", rows)
    new, overtaken = last["packet_in_use"], [sent for sent in range(oldest, last["packet_in_use"])]
    acknowledged = last["latest_acknowledged_packet"]
    seen = next(row["step"] for row in rows if row["latest_acknowledged_packet"] == acknowledged)
    arrived = acknowledged + rows[acknowledged]["delay_of_packet_sent"]
    note("one-per-step", "one packet per control step", text(a[0] - RADIUS, TOP - 13, "one packet per control step", BODY, SOFT))
    two_lines("overtakes", a[arrived] + 6, BOTTOM - 14, f"{new} overtakes", " and ".join(map(str, overtaken)), INK)
    two_lines("travelling", a[now] + 14, TOP + 34, "still on", "the way", SOFT)
    note("possible-age", "possible age", text(b[oldest] - 9, TOP - 13, "possible age", BODY, SOFT, anchor="end")
         + "".join(text(b[sent], TOP - 13, str(now - sent), BODY, IN_ORDER if sent == oldest else INK, sent == oldest, "middle")
                   for sent in range(oldest, now + 1)))
    two_lines("acknowledged", b[0] + 5, BOTTOM - 14, "acknowledged", f"at step {seen}", SOFT)
    two_lines("in-order", b[arrived] + 3, BOTTOM - 14, "in-order", "arrival", IN_ORDER)

    defs = "".join(
        f'<marker id="{name}" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="{size}" markerHeight="{size}" '
        f'orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0 0.4 L5.6 3 L0 5.6 Z" fill="{color}"/></marker>'
        for name, size, color in (("arrow-rule", 4.5, RULE), ("arrow-ink", 6.5, INK)))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" '
           f'text-rendering="geometricPrecision" font-family="{STACK}" font-size="{BODY}" data-spec="fig2-timing" '
           f'data-spec-version="1"><defs>{defs}</defs><rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>'
           f'{"".join(helpers.body)}</svg>')
    spec = {
        "meta": {
            "id": "fig2-timing", "title": "Why the age of an observation is hidden", "family": "ai", "venue": "acl",
            "kind": "architecture", "figure_kind": "comparison", "column": "double", "width_pt": W, "max_height_pt": H,
            "template": "ai", "direction": "left-right", "palette": "custom", "font": FONT, "step_markers": "none",
            "language": "en", "version": 1, "caption_draft": CAPTION,
            "ai": {"kinds": ["side-by-side-contrast", "concept-schematic"], "subfield": "rl-robotics",
                   "arrangement": "panels-row", "grouping": ["whitespace"], "samples": "image",
                   "materials": ["StackCube render of the paper's own task", "example computed with the project's delay channel"]},
            "notes": "Journal figure, 160 mm text width; venue only sets the width band. Both panels share one time axis, so "
                     "lines meet at the last step on purpose."},
        "style_overrides": {"palette_roles": {"module": "#ffffff", "stroke": SOFT, "text": INK, "lane": GROUND, "accent": IN_ORDER}},
        "nodes": helpers.nodes, "edges": helpers.edges, "annotations": helpers.annotations, "legend": {"mode": "none"}}
    return svg, spec


if __name__ == "__main__":
    out = Path(sys.argv[1])
    drawing, description = build(out)
    (out / "fig.svg").write_text(drawing, encoding="utf-8", newline="\n")
    (out / "spec.json").write_text(json.dumps(description, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print("wrote fig.svg and spec.json")
