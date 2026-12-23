#!/usr/bin/env python3
"""Figure 1 (framework): one hidden age, two ways to act on it.

Drawn as SVG under the FigGenie contract (1 unit = 1 pt, one <g> per spec element) and checked with its check.py.
The bars are the real posterior in source_tables/posterior_example.csv. The robot pictures are simulator renders
composed by compose_images.py. build_fig1.py runs the whole chain.

    FIGGENIE=<path to skills/figgenie-paper-diagram> python make_fig1.py <output directory>   # writes fig.svg and spec.json
"""
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE.parents[1] / "source_tables" / "posterior_example.csv"
sys.path.insert(0, str(Path(os.environ["FIGGENIE"]) / "scripts"))
from measure_text import width_of  # noqa: E402

FONT, STACK = "arial", "Arimo, 'Liberation Sans', Arial, Helvetica, sans-serif"
W, H = 454, 206
BODY, TITLE = 8, 8.5

INK, SOFT, RULE = "#1c1e21", "#5b6470", "#9aa1ab"
BAR, GROUND = "#c9cdd3", "#f3f4f6"
ACCENT, ACCENT_TINT = "#1f55b0", "#e4ecf8"
WRONG = "#c0392b"

CAPTION = (
    "Acting on an observation of unknown age. Delayed acknowledgements give a distribution over the feasible ages. "
    "Averaging over ages (top) mixes the actions that the frozen policy proposes for different candidate states. Our "
    "rule (bottom) commits to one deliberately old age k(alpha), rolls the observation forward by that many steps and "
    "queries the same policy there. At alpha = 1 it reduces to in-order arrival.")

nodes, edges, lanes, annotations, body = [], [], [], [], []


def width(text, size=BODY, bold=False):
    return width_of(text, FONT, size, bold)[0]


def esc(value):
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, value, size=BODY, fill=INK, bold=False, anchor="start", italic=False):
    style = (' font-weight="bold"' if bold else "") + (' font-style="italic"' if italic else "")
    align = f' text-anchor="{anchor}"' if anchor != "start" else ""
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}"{style}{align}>{esc(value)}</text>'


def quantile_age(x, y, fill, suffix="", size=TITLE):
    """k(alpha) with italic letters, optionally followed by a word."""
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" font-weight="bold" text-anchor="middle">'
            f'<tspan font-style="italic">k</tspan>(<tspan font-style="italic">\u03b1</tspan>){suffix}</text>')


def group(kind, ident, inner, **data):
    extra = "".join(f' data-{key.replace("_", "-")}="{value}"' for key, value in data.items())
    prefix = {"node": "n", "edge": "e", "lane": "l", "annotation": "a"}[kind]
    body.append(f'<g id="{prefix}:{ident}" data-kind="{kind}"{extra}>{inner}</g>')


def node(ident, label, kind, inner, role="existing", **spec):
    group("node", ident, inner, role=role, **({"scale": "data"} if kind == "chart" else {}))
    nodes.append({"id": ident, "label": label, "kind": kind, "role": role, **spec})


def picture(ident, href, x, y, w, h, role="illustration", extra="", novel="existing"):
    node(ident, "", "image", f'<image x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" href="{href}"/>{extra}',
         role=novel, image={"src": href, "role": role})


def edge(ident, source, target, path, *, color=SOFT, stroke=0.9, marker="arrow", dash="", kind="data", inner=""):
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    head = f' marker-end="url(#{marker})"' if marker else ""
    group("edge", ident, f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{stroke}"{dashes}{head}/>{inner}',
          **{"from": source, "to": target, "edge_kind": kind})
    edges.append({"id": ident, "from": source, "to": target, "kind": kind,
                  "style": "dashed" if dash else "solid", "weight": "main" if stroke > 1.2 else "normal"})


def note(ident, value, inner, anchor=None, kind="label"):
    group("annotation", ident, inner, **({"anchor": anchor} if anchor else {}))
    annotations.append({"id": ident, "text": value, "kind": kind, **({"anchor": anchor} if anchor else {})})


def ground(left, right, y):
    return f'<path d="M{left:.2f} {y:.2f} H{right:.2f}" fill="none" stroke="{RULE}" stroke-width="0.8" stroke-linecap="round"/>'


def verdict(cx, cy, ok):
    fill = ACCENT if ok else WRONG
    mark = (f"M{cx - 2.9:.2f} {cy + 0.1:.2f} L{cx - 0.9:.2f} {cy + 2.2:.2f} L{cx + 3.1:.2f} {cy - 2.2:.2f}" if ok else
            f"M{cx - 2.2:.2f} {cy - 2.2:.2f} L{cx + 2.2:.2f} {cy + 2.2:.2f} M{cx + 2.2:.2f} {cy - 2.2:.2f} "
            f"L{cx - 2.2:.2f} {cy + 2.2:.2f}")
    return (f'<g data-symbol="verdict"><circle cx="{cx:.2f}" cy="{cy:.2f}" r="5.2" fill="{fill}" stroke="#ffffff" '
            f'stroke-width="0.8"/><path d="{mark}" fill="none" stroke="#ffffff" stroke-width="1.3" '
            f'stroke-linecap="round" stroke-linejoin="round"/></g>')


def padlock(cx, cy, fill):
    return (f'<g data-symbol="padlock"><path d="M{cx - 2.9:.2f} {cy - 0.6:.2f} V{cy - 3.4:.2f} '
            f'A2.9 2.9 0 0 1 {cx + 2.9:.2f} {cy - 3.4:.2f} V{cy - 0.6:.2f}" fill="none" stroke="{fill}" stroke-width="1.3"/>'
            f'<rect x="{cx - 4.6:.2f}" y="{cy - 0.8:.2f}" width="9.2" height="7.2" rx="1.2" fill="{fill}"/></g>')


def clock(cx, cy, radius, stroke, fill="#ffffff"):
    return (f'<g data-symbol="clock"><circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="0.9"/><path d="M{cx:.2f} {cy - radius * 0.6:.2f} V{cy:.2f} L{cx + radius * 0.45:.2f} '
            f'{cy + radius * 0.3:.2f}" fill="none" stroke="{stroke}" stroke-width="0.9" stroke-linecap="round" '
            f'stroke-linejoin="round"/></g>')


def build():
    with TABLE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    chosen = next(index for index, row in enumerate(rows) if row["is_quantile_090"] == "1")

    # ---------------- lanes on the right: the same geometry twice ----------------
    lane_x, lane_w, lane_h = 224, W - 224, 88
    tops = {"average": 3, "ours": 101}
    for order, (name, label, fill, ink) in enumerate((
            ("average", "Average over ages", GROUND, SOFT),
            ("ours", "Commit to one age (ours)", ACCENT_TINT, ACCENT))):
        top = tops[name]
        group("lane", f"lane-{name}",
              f'<rect x="{lane_x}" y="{top}" width="{lane_w}" height="{lane_h}" rx="4" fill="{fill}"/>'
              + text(lane_x + 7, top + 11.5, label, TITLE, ink, bold=True), order=order)
        lanes.append({"id": f"lane-{name}", "label": label, "kind": "lane", "orientation": "horizontal", "order": order})

    # ---------------- stale observation ----------------
    ox, oy, side = 1, 54, 82
    picture("observation", "stale.png", ox, oy + side - 78, side, 70, role="sample-input",
            extra=ground(ox + 8, ox + side - 8, oy + side - 8)
            + f'<rect x="{ox}" y="{oy}" width="{side}" height="{side}" rx="3" fill="none" stroke="{RULE}" stroke-width="0.8"/>')
    note("observation-label", "Old observation", text(ox + side / 2, oy - 6, "Old observation", TITLE, INK, True, "middle"), "observation")
    note("age-unknown", "age ?", clock(ox + 14, oy + 14, 6.2, INK)
         + text(ox + 23, oy + 18.2, "?", TITLE + 4, INK, True), "observation", "callout")

    # ---------------- age posterior, drawn to scale ----------------
    px, base, bar_w, gap, scale = 110, 136, 7.6, 2.0, 218
    bars, tops_of = [], []
    for index, row in enumerate(rows):
        height = float(row["probability"]) * scale
        x = px + index * (bar_w + gap)
        tops_of.append(base - height)
        bars.append(f'<rect x="{x:.2f}" y="{base - height:.2f}" width="{bar_w}" height="{height:.2f}" '
                    f'fill="{ACCENT if index == chosen else BAR}"/>')
    right = px + len(rows) * (bar_w + gap) - gap
    bars.append(f'<path d="M{px - 3} {base} H{right + 3:.2f}" fill="none" stroke="{RULE}" stroke-width="0.8"/>')
    node("posterior", "Age posterior", "chart", "".join(bars), size_hint="m")
    note("posterior-label", "Age posterior", text((px + right) / 2, oy - 6, "Age posterior", TITLE, INK, True, "middle"), "posterior")
    note("age-axis", "new, old", text(px, base + 9.5, "new", BODY, SOFT) + text(right, base + 9.5, "old", BODY, SOFT, anchor="end"), "posterior")
    centre = px + chosen * (bar_w + gap) + bar_w / 2
    note("quantile", "k(\u03b1)", quantile_age(centre - 1, tops_of[chosen] - 5, ACCENT), "posterior")

    # ---------------- candidate states ----------------
    pose_x, pose_w, pose_h, floor = lane_x + 7, 100, 56, 73
    for name, ident, href in (("average", "candidates", "ghosts.png"), ("ours", "rollout", "rollout.png")):
        picture(ident, href, pose_x, tops[name] + floor - pose_h, pose_w, pose_h, novel="novel" if name == "ours" else "existing",
                extra=ground(pose_x, pose_x + pose_w, tops[name] + floor))
    y_steps = tops["ours"] + floor + 8
    note("rollout-steps", "k(\u03b1) steps", f'<path d="M{pose_x + 8} {y_steps} H{pose_x + 27}" fill="none" stroke="{ACCENT}" stroke-width="0.9"/>'
         f'<path d="M{pose_x + 72} {y_steps} H{pose_x + 92}" fill="none" stroke="{ACCENT}" stroke-width="0.9" marker-end="url(#arrow-steps)"/>'
         + quantile_age(pose_x + 49.5, y_steps + 2.7, ACCENT, " steps", BODY), "rollout")

    # ---------------- one frozen policy across both lanes ----------------
    qx, qw = lane_x + 119, 36
    qy, qh = tops["average"] + 20, tops["ours"] + lane_h - 8 - (tops["average"] + 20)
    mid = qy + qh / 2
    node("policy", "Frozen policy", "module",
         f'<rect x="{qx}" y="{qy}" width="{qw}" height="{qh}" rx="4" fill="#ffffff" stroke="{SOFT}" stroke-width="0.9"/>'
         + padlock(qx + qw / 2, mid - 15, INK)
         + text(qx + qw / 2, mid + 4.5, "Frozen", BODY, INK, True, "middle")
         + text(qx + qw / 2, mid + 14, "policy", BODY, INK, True, "middle"), train_state="frozen")

    # ---------------- robots after acting ----------------
    rx, rw, rh = W - 47, 45, 56
    for name, href, ok in (("average", "fallen.png", False), ("ours", "upright.png", True)):
        picture(f"robot-{name}", href, rx, tops[name] + floor - rh, rw, rh, role="sample-output", novel="novel" if ok else "existing",
                extra=ground(rx, rx + rw, tops[name] + floor))
        note(f"verdict-{name}", "works" if ok else "fails", verdict(rx + rw - 6, tops[name] + 12, ok), f"robot-{name}", "verdict")

    # ---------------- flows ----------------
    y_obs = 98
    edge("obs-posterior", "observation", "posterior", f"M{ox + side + 2} {y_obs} H{px - 6}")
    y_top = tops["average"] + 50
    edge("all-ages", "posterior", "candidates", f"M{px} {y_top + 5} V{y_top} H{lane_x + 6}",
         inner=f'<path d="M{right:.2f} {y_top + 5} V{y_top}" fill="none" stroke="{SOFT}" stroke-width="0.9"/>')
    y_low = tops["ours"] + 50
    edge("one-age", "posterior", "rollout", f"M{centre:.2f} {base + 2} V{y_low} H{lane_x + 6}", color=ACCENT, stroke=1.6,
         marker="arrow-accent")
    entry, leave = pose_x + pose_w + 2, qx + qw + 2
    for index, offset in enumerate((-16, -5.5, 5, 15.5)):
        y = tops["average"] + 50 + offset
        edge(f"average-query-{index}", "candidates", "policy", f"M{entry} {y} H{qx - 2}", stroke=0.7, marker="arrow-small")
    y_ours = tops["ours"] + 50
    edge("ours-query", "rollout", "policy", f"M{entry} {y_ours} H{qx - 2}", color=ACCENT, stroke=1.6, marker="arrow-accent")
    # actions: several disagreeing proposals and their mean, against a single one
    y_avg, tip = tops["average"] + 50, rx - 3
    fan = "".join(f'<path d="M{leave} {y_avg} L{leave + 15} {y_avg + dy}" fill="none" stroke="{RULE}" stroke-width="0.7" '
                  f'marker-end="url(#arrow-small)"/>' for dy in (-17, -9, 11, 18))
    edge("average-action", "policy", "robot-average", f"M{leave} {y_avg} H{tip}", color=INK, stroke=1.2, marker="arrow-ink", inner=fan)
    edge("ours-action", "policy", "robot-ours", f"M{leave} {y_ours} H{tip}", color=ACCENT, stroke=1.6, marker="arrow-accent")
    # the loop back through the network
    y_net = H - 6
    label = "network with hidden delay"
    nx, nw = 250, width(label) + 17
    before_label = f"M{rx + rw / 2} {tops['ours'] + lane_h + 1} V{y_net} H{nx + nw:.2f}"
    edge("network", "robot-ours", "observation", f"M{nx - 3} {y_net} H{ox + side / 2} V{oy + side + 3}", dash="2.4 1.8", kind="feedback",
         inner=f'<path d="{before_label}" fill="none" stroke="{SOFT}" stroke-width="0.9" stroke-dasharray="2.4 1.8"/>')
    edge("acknowledgements", "robot-ours", "posterior", f"M{px + 22} {y_net} V{base + 4}", dash="2.4 1.8", kind="feedback")
    note("network-label", label, clock(nx + 4.6, y_net, 3.8, SOFT) + text(nx + 11, y_net + 2.7, label, BODY, SOFT))
    note("ack-label", "acks", text(px + 26, y_net - 8, "acknowledgements", BODY, SOFT))

    defs = "".join(
        f'<marker id="{name}" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="{size}" markerHeight="{size}" '
        f'orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0 0.4 L5.6 3 L0 5.6 Z" fill="{color}"/></marker>'
        for name, size, color in (("arrow", 5.5, SOFT), ("arrow-small", 4, SOFT), ("arrow-ink", 6, INK), ("arrow-accent", 7, ACCENT),
                                  ("arrow-steps", 4.5, ACCENT)))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}pt" height="{H}pt" '
           f'text-rendering="geometricPrecision" font-family="{STACK}" font-size="{BODY}" data-spec="fig1-framework" '
           f'data-spec-version="1"><defs>{defs}</defs><rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>'
           f'{"".join(body)}</svg>')
    spec = {
        "meta": {
            "id": "fig1-framework", "title": "Average over ages or commit to one upper-quantile age", "family": "ai",
            "venue": "acl", "kind": "architecture", "figure_kind": "comparison", "column": "double", "width_pt": W,
            "max_height_pt": H, "template": "ai", "direction": "left-right", "palette": "custom", "font": FONT,
            "step_markers": "none", "language": "en", "version": 1, "caption_draft": CAPTION,
            "ai": {"kinds": ["side-by-side-contrast", "stage-pipeline"], "variant": "old-vs-new", "subfield": "rl-robotics",
                   "arrangement": "lanes", "grouping": ["tinted-regions", "whitespace"], "samples": "image",
                   "materials": ["MuJoCo Hopper renders of the paper's own policies", "one real age posterior"]},
            "notes": "Journal figure, 160 mm text width; venue only sets the width band. Method names and numbers stay in "
                     "the caption (author rule: the framework figure shows what is new, the text explains)."},
        "style_overrides": {"palette_roles": {"module": "#ffffff", "stroke": SOFT, "text": INK, "lane": GROUND, "accent": ACCENT}},
        "lanes": lanes, "nodes": nodes, "edges": edges, "annotations": annotations, "legend": {"mode": "none"}}
    return svg, spec


if __name__ == "__main__":
    drawing, description = build()
    out = Path(sys.argv[1])
    (out / "fig.svg").write_text(drawing, encoding="utf-8", newline="\n")
    (out / "spec.json").write_text(json.dumps(description, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print("wrote fig.svg and spec.json")
