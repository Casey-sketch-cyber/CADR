"""The committed tables behind the paper figures match the code and the published results."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "figures" / "src"))
import prepare_figure_data as figure_data  # noqa: E402

TABLES = ROOT / "paper" / "figures" / "source_tables"
RESULTS = ROOT / "results" / "revision"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class PaperFigureDataTest(unittest.TestCase):
    def test_tables_that_need_no_archive_rebuild_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(figure_data, "TABLES", Path(directory)):
            figure_data.posterior_example()
            figure_data.forgetting_sweep()
            for name in ("posterior_example.csv", "forgetting_sweep.csv"):
                self.assertEqual(read(Path(directory) / name), read(TABLES / name))

    def test_posterior_example_separates_the_three_rules(self) -> None:
        rows = read(TABLES / "posterior_example.csv")
        self.assertAlmostEqual(sum(float(row["probability"]) for row in rows), 1.0, places=5)
        chosen = next(int(row["age"]) for row in rows if row["is_quantile_090"] == "1")
        in_order = next(int(row["age"]) for row in rows if row["is_in_order_age"] == "1")
        mode = max(rows, key=lambda row: float(row["probability"]))
        self.assertLess(int(mode["age"]), chosen)
        self.assertLess(chosen, in_order)
        self.assertEqual(in_order, len(rows) - 1)

    def test_in_order_rule_never_underestimates_age(self) -> None:
        rows = read(TABLES / "age_hit_rate.csv")
        self.assertEqual([row["scenario"] for row in rows], list(figure_data.STOCHASTIC))
        for row in rows:
            self.assertEqual(float(row["in_order_under"]), 0)
            self.assertGreater(float(row["posterior_mode_hit"]), float(row["in_order_hit"]))
            for rule in ("in_order", "posterior_mode"):
                shares = [float(row[f"{rule}_{part}"]) for part in ("hit", "under", "over")]
                self.assertAlmostEqual(sum(shares), 1.0, places=5)

    def test_pooled_ablation_is_the_mean_of_published_scenarios(self) -> None:
        published = {(row["scenario"], row["method"], row["tau"]): float(row["mean"])
                     for row in read(RESULTS / "E3" / "absolute.csv")}
        ids = {"Post-Avg(48)": ("full_hazard", "48"), "Post-Avg(12)": ("full_hazard", "12"),
               "MAP(12)": ("ack_map_hazard", "12"), "UQ(12, 0.90)": ("upper_quantile", "12"),
               "In-Order": ("in_order_age", "48")}
        groups = {"fixed_4_8_16": figure_data.FIXED, "stochastic_six": figure_data.STOCHASTIC}
        for row in read(TABLES / "ablation_pooled.csv"):
            means = [published[(scene, *ids[row["stage"]])] for scene in groups[row["group"]]]
            self.assertAlmostEqual(float(row["mean"]), sum(means) / len(means), delta=1e-3)

    def test_offset_curve_matches_the_published_summary(self) -> None:
        published = {(row["scenario"], row["offset"]): row
                     for row in read(RESULTS / "E1" / "offset_summary" / "absolute.csv")}
        for row in read(TABLES / "age_offset_curve.csv"):
            if row["offset"] != "0":  # offset 0 comes from the oracle-age runs
                for key in ("mean", "ci95_low", "ci95_high"):
                    self.assertAlmostEqual(float(row[key]), float(published[row["scenario"], row["offset"]][key]), places=3)


if __name__ == "__main__":
    unittest.main()
