#!/usr/bin/env python3
"""Compose the robot pictures of Fig. 1 from the simulator renders in paper/figures/assets.

    python compose_images.py <output directory>

The candidate states are consecutive control steps of one real hop: a state observed k steps ago has moved on by k steps.
Eight steps move the robot by only a fraction of its width, so the poses are spread out evenly (the caption says so).
The two robots after acting show one moment of the replayed episode in the qualitative figure, at one common scale.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets"
TABLE = HERE.parents[1] / "source_tables" / "posterior_example.csv"
PIXELS_PER_POINT = 600 / 72  # 600 dpi at final size
FIRST = 225  # control step of the observed pose: the foot is down and pushes off over the next steps
MARGIN = 0.03


def load(path):
    """Read an RGBA render with premultiplied alpha, so that scaling leaves no halo."""
    image = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255
    image = image.copy()
    image[..., :3] *= image[..., 3:]
    return image


def trim(image, ground):
    """Cut out the robot. Return it with the height of its lowest pixel above the ground line."""
    rows, columns = np.where(image[..., 3] > 0.02)
    cut = image[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    return cut, ground - rows.max()


def top(pose):
    image, lift, _ = pose
    return image.shape[0] + max(lift, 0)


def resize(image, scale):
    size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
    return np.stack([np.asarray(Image.fromarray(image[..., channel]).resize(size, Image.LANCZOS)) for channel in range(4)], -1).clip(0, 1)


def paste(canvas, image, left, bottom, opacity=1.0):
    """Blend `image` over `canvas` with its lower left corner at (left, bottom)."""
    top, left = round(bottom) - image.shape[0], round(left)
    y0, x0 = max(top, 0), max(left, 0)
    y1, x1 = min(top + image.shape[0], canvas.shape[0]), min(left + image.shape[1], canvas.shape[1])
    part = image[y0 - top:y1 - top, x0 - left:x1 - left] * opacity
    canvas[y0:y1, x0:x1] = part + canvas[y0:y1, x0:x1] * (1 - part[..., 3:])


def save(canvas, path):
    straight = canvas.copy()
    alpha = straight[..., 3:]
    straight[..., :3] = np.divide(straight[..., :3], alpha, out=np.zeros_like(straight[..., :3]), where=alpha > 0).clip(0, 1)
    Image.fromarray((straight * 255).round().astype(np.uint8), "RGBA").save(path, optimize=True)


def row_of_poses(poses, width, height, path, tallest=None):
    """Draw (cut-out, height above ground, opacity) triples evenly spaced on one ground line at the bottom of the canvas."""
    canvas = np.zeros((round(height * PIXELS_PER_POINT), round(width * PIXELS_PER_POINT), 4), np.float32)
    scale = canvas.shape[0] * (1 - MARGIN) / (tallest or max(top(pose) for pose in poses))
    drawn = [(resize(image, scale), max(lift, 0) * scale, opacity) for image, lift, opacity in poses]
    edge = canvas.shape[1] * MARGIN
    first, last = edge + drawn[0][0].shape[1] / 2, canvas.shape[1] - edge - drawn[-1][0].shape[1] / 2
    centres = np.linspace(first, last, len(drawn)) if len(drawn) > 1 else [canvas.shape[1] / 2]
    order = sorted(range(len(drawn)), key=lambda index: drawn[index][2])  # the faintest pose lies at the back
    for index in order:
        image, lift, opacity = drawn[index]
        paste(canvas, image, centres[index] - image.shape[1] / 2, canvas.shape[0] - lift, opacity)
    save(canvas, path)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    with TABLE.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    share = [float(row["probability"]) for row in rows]
    chosen = next(index for index, row in enumerate(rows) if row["is_quantile_090"] == "1")
    strip = json.loads((ASSETS / "hopper_strip" / "strip.json").read_text(encoding="utf-8"))
    frames = {frame["step"]: frame for frame in strip["frames"]}

    def pose(age, colour, opacity):
        return (*trim(load(ASSETS / "hopper_strip" / frames[FIRST + age][colour]), strip["ground_row"]), opacity)

    row_of_poses([pose(0, "neutral", 1)], 82, 70, out / "stale.png")
    row_of_poses([pose(age, "neutral", 0.16 + 0.74 * p / max(share)) for age, p in enumerate(share)], 100, 56, out / "ghosts.png")
    path = [(age, 0.22 + 0.30 * age / chosen) for age in range(0, chosen, 2)]
    row_of_poses([*(pose(age, "neutral", opacity) for age, opacity in path), pose(chosen, "ours", 1)], 100, 56, out / "rollout.png")

    episode = json.loads((ASSETS / "assets_manifest.json").read_text(encoding="utf-8"))["qualitative"]
    step = episode["fall_steps"]["full_hazard"]
    after = {name: (*trim(load(ASSETS / "qualitative" / file), episode["ground_row"]), 1) for name, file in (
        ("fallen", f"full_hazard_{step:04}_fall_neutral.png"), ("upright", f"upper_quantile_{step:04}_neutral.png"))}
    for name, robot in after.items():
        row_of_poses([robot], 45, 56, out / f"{name}.png", max(map(top, after.values())))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
