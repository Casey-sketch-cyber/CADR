"""Render the same timeline and horizontal tracking offset for all methods.

The figure shows the 60 steps before the first of the three runs ends, one frame every 10 steps. The window follows
from the run lengths alone. Fig. 1 also needs one shared moment in neutral grey: the fall pose of the first run to end
and the pose of our rule at the same step.
"""
from concurrent.futures import ProcessPoolExecutor
from shutil import copyfile

import numpy as np

from common import (ASSETS, COLOURS, METHODS, ROOT, load, manifest, parser,
                    record, sheet, source, versions)
from locomotion import Studio, bounds
from replay import SCENARIO, config

OUT = ASSETS / "qualitative"
OURS = METHODS[2]


def timeline(lengths, falls):
    ends = [lengths[m] for m in METHODS if falls[m] is not None]
    first = min(ends, default=1000)
    shared = list(range(first-60, first+1, 10))
    dense = {t for end in ends for t in range(end-100, end+101, 2)}
    plan = {}
    for m in METHODS:
        end = lengths[m]
        last = {end, end-1 if falls[m] is not None else end}
        dump = set(range(230, end+1, 10)) | {t for t in dense if 0 <= t <= end}
        plan[m] = dict(keep=set(shared), all_steps=sorted(dump | set(shared) | last))
    return shared, plan


def framing(scratch, plan, falls):
    limits = []
    for m in METHODS:
        steps = plan[m]["all_steps"] + ([falls[m]] if falls[m] else [])
        q = np.load(scratch / f"{m}.npy")[steps]
        boxes = bounds("hopper", q)
        boxes[:, [0, 2]] -= q[:, :1]
        limits.append(boxes)
    boxes = np.concatenate(limits)
    left, low = boxes[:, :2].min(axis=0)
    right, high = boxes[:, 2:].max(axis=0)
    low = min(low, 0)
    ppm = int(552 / max(right-left, high-low))
    # Keep the torso as near the centre as the most extended pose allows.
    offset = float(np.clip(0, right-276/ppm, left+276/ppm))
    ground = int(576 + low*ppm)
    return ppm, ground, offset


def render(args, m, plan, fall, moment, framing_args):
    c = load(args.scratch / "selection.json")
    seed = c["training_seed"]
    i = c["episode"]
    states = np.load(args.scratch / f"{m}.npy")
    dump = args.scratch / "frames" / m
    ppm, ground, offset = framing_args
    studio = Studio("hopper", (600, 600), ppm, ground)
    meta = dict(task="hopper", training_seed=seed, episode=i, method=m,
                environment_seed=config(seed, m)["eval_seed"]+100_003*i,
                versions=versions("mujoco"), **source(args.archive, "hopper", seed),
                dynamics=source(args.archive, "hopper", seed, "cadr"))
    images = []
    extra = [t for t in (fall, moment if m == OURS else None) if t]
    for t in sorted({*plan["all_steps"], *extra}):
        x = states[t, 0]+offset
        studio.pose(states[t], x)
        colours = [m]
        if t == moment and (t == fall or m == OURS):
            colours.append("neutral")
        for k in colours:
            suffix = ("_fall" if t == fall else "") + ("_neutral" if k == "neutral" else "")
            file = f"{m}_{t:04}{suffix}.png"
            studio.render(COLOURS[k], dump / file)
            if t in plan["keep"] or t == fall or k == "neutral":
                copyfile(dump / file, OUT / file)
                images.append(record(OUT / file, step=t, colour=COLOURS[k], camera=studio.camera(x),
                                     extra_steps=max(0, t-c["lengths"][m]), **meta))
    studio.close()
    sheet(sorted(dump.glob("*.png")), args.scratch / f"C_{m}.png", 12, (130, 130))
    return images


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    c = load(args.scratch / "selection.json")
    falls = load(args.scratch / "falls.json")
    shared, plan = timeline(c["lengths"], falls)
    framing_args = framing(args.scratch, plan, falls)
    moment = min((t for t in falls.values() if t), default=0)
    print("Shared steps", shared, "scale, ground, dx", framing_args, "neutral pair at", moment, flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(render, args, m, plan[m], falls[m], moment, framing_args)
                for m in METHODS]
        images = [image for job in jobs for image in job.result()]
    manifest("qualitative", images, **c, scenario=SCENARIO, shared_steps=shared,
             fall_steps=falls, extra_steps={m: t-c["lengths"][m] if t else 0 for m, t in falls.items()},
             tracking_offset_m=framing_args[2], ground_row=framing_args[1],
             metres_per_pixel=1/framing_args[0], episode_index_base=0,
             step="Completed transitions. Row t shows action inputs at t-1 and the resulting pose at t.",
             in_order_posterior="Diagnostic hazard posterior at tau 48. Unused by the controller.")
    sheet([ROOT / i["file"] for i in images], args.scratch / "C.png", 5, (178, 178), both=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    main(p.parse_args())
