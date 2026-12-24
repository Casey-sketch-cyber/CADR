"""Shared paths, provenance, compositing and inspection helpers."""
import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
FIG = ROOT / "paper/figures"
ASSETS = FIG / "assets"
sys.path.insert(0, str(ROOT / "src"))
COLOURS = dict(neutral="#5b6470", full_hazard="#e39a2d", in_order_age="#1f9680",
               upper_quantile="#1f55b0")
METHODS = tuple(COLOURS)[1:]
SEEDS = (103, 104, 105)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, required=True, help="root containing artifacts/remote and research")
    p.add_argument("--scratch", type=Path, required=True)
    return p


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def checkpoint(archive, task, seed, kind="iql"):
    name = {"iql": "checkpoint.pt", "cadr": "dynamics_checkpoint.pt",
            "dp": "checkpoints/best_eval_success_once.pt"}[kind]
    return archive / "artifacts/remote" / f"formal_v1_{kind}_{task}_seed{seed}" / name


def source(archive, task, seed, kind="iql"):
    path = checkpoint(archive, task, seed, kind)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    relative = path.relative_to(archive).as_posix()
    key = relative.replace("artifacts/remote/", "runs/")
    with (ROOT / "docs/revision/handoff/checkpoint_index.csv").open(encoding="utf8") as f:
        expected = {r["recorded_sha256"] for r in csv.DictReader(f)
                    if r["role"] == "preferred" and r["server_relative_path"] == key}
    assert expected == {digest}, relative
    return dict(checkpoint=relative, checkpoint_sha256=digest)


def versions(*packages):
    return {"python": sys.version.split()[0], **{k: version(k) for k in
            ("torch", "numpy", "gymnasium", "Pillow", *packages)}}


def record(path, **meta):
    return dict(file=path.relative_to(ROOT).as_posix(), **meta)


def manifest(group, images, **details):
    path = ASSETS / "assets_manifest.json"
    data = load(path) if path.exists() else {"images": []}
    data[group] = details
    data["images"] = [i for i in data["images"] if i["set"] != group]
    data["images"] += [dict(set=group, **i) for i in images]
    save(path, data)


def cutout(rgb, mask, size):
    # Pillow's RGBa mode stores associated (premultiplied) colour.
    im = Image.fromarray(rgb)
    im.putalpha(Image.fromarray(mask))
    im = im.convert("RGBa").resize(size, Image.Resampling.BOX).convert("RGBA")
    x, y, r, b = im.getbbox()
    assert min(x, y, im.width - r, im.height - b) > 2, (x, y, r, b)
    return im


def sheet(paths, dest, cols, cell, both=False):
    w, h = cell
    n = 2 if both else 1
    canvas = Image.new("RGB", (cols*w*n, (h+20)*((len(paths)+cols-1)//cols)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            tile = im.convert("RGBA")
        tile.thumbnail(cell, Image.Resampling.LANCZOS)
        for j in range(n):
            dark = j if both else i % 2
            x, y = ((i % cols)*n+j)*w, (i//cols)*(h+20)
            draw.rectangle((x, y, x+w, y+h), fill="#192330" if dark else "white")
            canvas.paste(tile, (x+(w-tile.width)//2, y+(h-tile.height)//2), tile)
            draw.text((x+3, y+h+2), path.stem, fill="black")
    canvas.save(dest)
