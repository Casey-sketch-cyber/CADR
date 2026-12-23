"""Seed-103 mid-stride MuJoCo portraits with one shared physical scale."""
from concurrent.futures import ProcessPoolExecutor
from math import ceil

from common import ASSETS, COLOURS, ROOT, manifest, parser, record, sheet, source, versions
from locomotion import RESET, Studio, bounds, clean

STEPS = {"hopper": 127, "walker2d": 242, "halfcheetah": 380}


def portrait(task, args):
    step = STEPS[task]
    q = clean(args.archive, task, step)[step]
    left, _, right, _ = bounds(task, [q])[0]
    x = (left+right)/2
    width = ceil((right-left)*760)+80
    studio = Studio(task, (width, 1290), 760, 1240)
    studio.pose(q, x)
    path = ASSETS / "portraits" / f"{task}.png"
    studio.render(COLOURS["neutral"], path)
    studio.close()
    return record(path, task=task, step=step, training_seed=103, episode=0,
                  environment_seed=RESET, camera=studio.camera(x), colour=COLOURS["neutral"],
                  versions=versions("mujoco"), **source(args.archive, task, 103))


if __name__ == "__main__":
    args = parser().parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(portrait, task, args) for task in STEPS]
        images = [j.result() for j in jobs]
    manifest("portraits", images, scenario="clean_delay_0", ground_row=1240, metres_per_pixel=1/760)
    sheet([ROOT / i["file"] for i in images], args.scratch / "A_mujoco.png", 3, (300, 390), True)
