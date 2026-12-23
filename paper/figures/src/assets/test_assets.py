"""Checks for the extraction rules and for the exported files."""
import csv
import unittest

import numpy as np
from PIL import Image, ImageColor

from common import ASSETS, METHODS, ROOT, SEEDS, cutout, load
from qualitative import timeline
from replay import TABLES, config, schedule
from select_episode import rank30


class AssetTests(unittest.TestCase):
    def test_order_with_ties(self):
        tied = {(seed, i): dict.fromkeys(METHODS, 42) for seed in reversed(SEEDS)
                for i in reversed(range(20))}
        self.assertEqual(rank30(tied), (104, 9))

    def test_control_seeds_and_delays(self):
        for seed in SEEDS:
            configs = [config(seed, m) for m in METHODS]
            self.assertEqual([c["posterior_decay_time"] for c in configs], [48, 48, 12])
            self.assertEqual({c["eval_seed"] for c in configs}, {31000001})
            delays = [schedule(c, c["eval_seed"]) for c in configs]
            self.assertEqual(delays[0], delays[1])
            self.assertEqual(delays[1], delays[2])
            self.assertLessEqual(max(delays[0][:249]), 2)
            self.assertGreaterEqual(min(delays[0][249:]), 5)

    def test_time_limit_and_overlapping_windows(self):
        lengths = dict(zip(METHODS, [333, 400, 1000]))
        shared, plan = timeline(lengths, dict(zip(METHODS, [410, 489, None])))
        self.assertEqual(shared, [273, 283, 293, 303, 313, 323, 333])
        self.assertTrue({233, 333, 433, 500, 1000} <= set(plan[METHODS[2]]["all_steps"]))
        self.assertEqual(max(plan[METHODS[0]]["all_steps"]), 333)
        self.assertTrue(all(plan[m]["keep"] == set(shared) for m in METHODS))

    def test_mask_excludes_background_colour(self):
        mask = np.zeros((80, 80), bool)
        mask[18:62, 18:62] = True
        rgb = np.full((80, 80, 3), 255, np.uint8)
        rgb[mask] = [24, 80, 160]
        im = cutout(rgb, mask, (20, 20))
        np.testing.assert_allclose(im.getpixel((4, 4)), (24, 80, 160, 64), atol=1)

    def test_pngs(self):
        items = load(ASSETS / "assets_manifest.json")["images"]
        files = {ROOT / item["file"] for item in items}
        self.assertEqual(len(items), len(files))
        self.assertEqual(set(ASSETS.rglob("*.png")), files)
        self.assertLess(sum(f.stat().st_size for f in files), 12_000_000)
        for row in items:
            path = ROOT / row["file"]
            self.assertTrue(path.resolve().is_relative_to(ASSETS.resolve()))
            self.assertEqual(len(row["checkpoint_sha256"]), 64)
            with Image.open(path) as im:
                self.assertFalse(im.info)
                self.assertEqual(list(im.size), row["camera"]["size"])
                if row.get("background") == "white":
                    continue
                self.assertEqual(im.mode, "RGBA")
                l, t, r, b = im.getbbox()
                self.assertGreater(min(l, t, im.width-r, im.height-b), 2)
                if row["colour"].startswith("#"):
                    pixels = np.asarray(im)
                    mean = pixels[pixels[:, :, 3] == 255, :3].mean(axis=0)
                    np.testing.assert_allclose(mean, ImageColor.getrgb(row["colour"]), atol=9)

    def test_portraits(self):
        images = [r for r in load(ASSETS / "assets_manifest.json")["images"]
                  if r["set"] in ("portraits", "stackcube")]
        self.assertEqual(len(images), 5)
        self.assertEqual({i["camera"]["ground_row"] for i in images}, {1240})
        self.assertEqual({i["camera"]["metres_per_pixel"] for i in images}, {1/760})
        with Image.open(ASSETS / "portraits/stackcube.png") as cut, \
                Image.open(ASSETS / "portraits/stackcube_white.png") as white:
            expected = Image.new("RGB", cut.size, "white")
            expected.paste(cut, mask=cut.getchannel("A"))
            self.assertEqual(expected.tobytes(), white.tobytes())

    def test_strip(self):
        strip = load(ASSETS / "hopper_strip/strip.json")
        frames = strip["frames"]
        self.assertEqual([i["step"] for i in frames], list(range(225, 235)))
        for f in frames:
            masks = []
            for k in ("ours", "neutral"):
                with Image.open(ASSETS / "hopper_strip" / f[k]) as im:
                    masks.append(im.getchannel("A").tobytes())
            self.assertEqual(*masks)

    def test_traces(self):
        with (TABLES / "qualitative_replay_returns.csv").open() as f:
            runs = list(csv.DictReader(f))
        self.assertEqual(len(runs), 180)
        c = load(ASSETS / "assets_manifest.json")["qualitative"]
        scores = {}
        for run in runs:
            key = int(run["training_seed"]), int(run["episode"])
            scores.setdefault(key, {})[run["method"]] = float(run["local_return"])
        self.assertEqual(rank30(scores), (c["training_seed"], c["episode"]))
        self.assertEqual(c["returns"], scores[rank30(scores)])
        with (TABLES / "qualitative_hopper_ood_changepoint.csv").open() as f:
            rows = list(csv.DictReader(f))
        for m in METHODS:
            subset = [r for r in rows if r["method"] == m]
            self.assertEqual(len(subset), c["lengths"][m])
            total = 0.0
            for row in subset:
                total += float(row["reward"])
                self.assertEqual(total, float(row["cumulative_return"]))
            self.assertEqual(total, c["returns"][m])
            self.assertEqual(int(subset[-1]["terminated"]), int(c["fall_steps"][m] is not None))
            self.assertTrue(all((not r["selected_age"]) == (m == METHODS[0]) for r in subset))
            self.assertTrue(all(int(r["step"]) == i+1 for i, r in enumerate(subset)))


if __name__ == "__main__":
    unittest.main()
