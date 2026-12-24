"""The committed tables behind the paper figures match the code and the published results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "figures" / "src"))
import prepare_figure_data as figure_data  # noqa: E402

TABLES = ROOT / "paper" / "figures" / "source_tables"
ASSETS = ROOT / "paper" / "figures" / "assets"
RESULTS = ROOT / "results" / "revision"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class PaperFigureDataTest(unittest.TestCase):
    def test_tables_that_need_no_archive_rebuild_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(figure_data, "TABLES", Path(directory)):
            figure_data.posterior_example()
            figure_data.forgetting_sweep()
            figure_data.timing_example()
            for name in ("posterior_example.csv", "forgetting_sweep.csv", "timing_example.csv"):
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

    def test_timing_example_matches_its_caption(self) -> None:
        rows = [{key: int(value) for key, value in row.items()} for row in read(TABLES / "timing_example.csv")]
        for row in rows:
            if row["observation_changed"]:
                self.assertEqual((row["youngest_feasible_age"], row["oldest_feasible_age"]),
                                 (0, row["step"] - row["latest_acknowledged_packet"] - 1))
                self.assertLessEqual(row["true_age"], row["oldest_feasible_age"])
            else:
                self.assertEqual({row["youngest_feasible_age"], row["oldest_feasible_age"]}, {row["true_age"]})
        last = rows[-1]
        now, used, known = last["step"], last["packet_in_use"], last["latest_acknowledged_packet"]
        overtaken = [sent for sent in range(known + 1, used) if sent + rows[sent]["delay_of_packet_sent"] > now]
        held = [row["step"] for row in rows if row["packet_in_use"] == known and not row["observation_changed"]]
        oldest, youngest = now - last["oldest_feasible_age"], now - last["youngest_feasible_age"]
        text = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")
        caption = text[text.index("Why the age of an observation is hidden"):text.index("\\label{fig:timing}")]
        self.assertEqual(last["true_age"], 2)
        for statement in (
                "Packet {} overtakes packets {} and {}, so the new observation at step {} is two steps old".format(used, *overtaken, now),
                f"Packet {known} is the latest one acknowledged",
                f"any of packets {oldest} to {youngest}, and its age lies between 0 and $K_{now} = {last['oldest_feasible_age']}$",
                f"In-order arrival assumes the oldest of these, packet {oldest}",
                "as at steps {} and {}".format(*held)):
            self.assertIn(statement, caption)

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


class EpisodeFigureTest(unittest.TestCase):
    """The replayed episode follows its selection rule, and the text about it matches the trace."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = json.loads((ASSETS / "assets_manifest.json").read_text(encoding="utf-8"))
        cls.episode = cls.manifest["qualitative"]
        cls.returns = read(TABLES / "qualitative_replay_returns.csv")
        cls.trace = {method: [] for method in cls.episode["lengths"]}
        for row in read(TABLES / "qualitative_hopper_ood_changepoint.csv"):
            cls.trace[row["method"]].append(row)
        cls.text = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")

    def pairs(self, column: str) -> dict:
        pairs: dict = {}
        for row in self.returns:
            pairs.setdefault((int(row["training_seed"]), int(row["episode"])), {})[row["method"]] = float(row[column])
        self.assertEqual(len(pairs), 60)
        return pairs

    def test_episode_is_the_lower_median_gain_over_averaging(self) -> None:
        pairs = self.pairs("local_return")
        ranked = sorted(pairs, key=lambda key: (pairs[key]["upper_quantile"] - pairs[key]["full_hazard"], *key))
        self.assertEqual(ranked[29], (self.episode["training_seed"], self.episode["episode"]))
        self.assertEqual(pairs[ranked[29]], self.episode["returns"])

    def test_archived_returns_are_the_published_ones(self) -> None:
        published = {(row["method"], row["tau"]): float(row["mean"])
                     for row in read(RESULTS / "E3" / "absolute.csv") if row["scenario"] == "ood_changepoint"}
        gaps = []
        for method, tau in (("full_hazard", "48"), ("in_order_age", "48"), ("upper_quantile", "12")):
            archived, local = ([pair[method] for pair in self.pairs(column).values()] for column in ("archived_return", "local_return"))
            self.assertAlmostEqual(sum(archived) / 60, published[method, tau], places=6)
            gaps.append(abs(sum(local) - sum(archived)) / 60)
        self.assertIn(f"by {min(gaps):.1f} to {max(gaps):.1f} points", self.text)

    def test_win_counts_in_the_text(self) -> None:
        pairs = self.pairs("archived_return").values()
        in_order, averaging = (sum(pair["upper_quantile"] > pair[other] for pair in pairs) for other in ("in_order_age", "full_hazard"))
        self.assertIn(f"returns more than in-order arrival in {in_order} and more than averaging in {averaging}", self.text)

    def test_age_statements_in_the_text(self) -> None:
        first = min(self.episode["lengths"].values())
        used = {"full_hazard": "posterior_mean_age", "in_order_age": "selected_age", "upper_quantile": "selected_age"}
        errors = {}
        for method, rows in self.trace.items():
            self.assertEqual(len(rows), self.episode["lengths"][method])
            self.assertEqual(rows[-1]["terminated"], "1")
            errors[method] = {}
            for row in rows[250:first]:
                error = float(row[used[method]]) - int(row["true_age"])
                if row["observation_changed"] == "1":
                    errors[method][int(row["step"])] = error
                else:
                    self.assertEqual(error, 0)
        too_old = {method: 100 * sum(error > 0 for error in values.values()) / len(values) for method, values in errors.items()}
        self.assertIn(f"too old an age to {too_old['upper_quantile']:.0f}\\% of the new observations, "
                      f"against {too_old['in_order_age']:.0f}\\%", self.text)
        self.assertEqual(round(min(errors["full_hazard"].values())), -7)
        self.assertLess(min(error for step, error in errors["full_hazard"].items() if 330 < step <= 350), -3)
        self.assertGreater(min(error for step, error in errors["full_hazard"].items() if step > 350), -2.1)
        self.assertEqual(min(errors["in_order_age"].values()), 0)
        self.assertEqual([error for error in errors["upper_quantile"].values() if error < 0], [-1])

    def test_every_render_is_listed_and_used(self) -> None:
        listed = {ROOT / image["file"] for image in self.manifest["images"]}
        self.assertEqual(listed, set(ASSETS.rglob("*.png")))
        first = min(self.episode["lengths"].values())
        self.assertEqual(self.episode["shared_steps"], list(range(first - 60, first + 1, 10)))
        for method in self.trace:
            self.assertEqual(self.episode["extra_steps"][method], 15)
            for step in self.episode["shared_steps"]:
                self.assertIn(ASSETS / "qualitative" / f"{method}_{step:04}.png", listed)


if __name__ == "__main__":
    unittest.main()
