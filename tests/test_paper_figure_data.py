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
                f"Packet {known} is the newest one acknowledged",
                f"any of packets {oldest} to {youngest}, and its age lies between 0 and $K_{now} = {last['oldest_feasible_age']}$",
                f"The oldest possible age belongs to packet {oldest}",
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

    def test_results_match_the_published_means(self) -> None:
        published = figure_data.published_means()
        rows = {(row["block"], row["delay_pattern"], row["method"]): row for row in read(TABLES / "results_by_pattern.csv")}
        for block, (robot, seeds, patterns, sources) in figure_data.BLOCKS.items():
            for method in sources:
                means = [float(rows[block, pattern, method]["mean"]) for pattern in patterns]
                for pattern, mean in zip(patterns, means, strict=True):
                    if (block, pattern, method) in published:
                        self.assertAlmostEqual(mean, published[block, pattern, method], delta=1e-3)
                average = rows[block, "average", method]
                self.assertAlmostEqual(float(average["mean"]), sum(means) / len(means), delta=1e-3)
                self.assertEqual(int(average["policies"]), len(seeds))
                if "true" in sources:
                    share = 100 * float(average["mean"]) / float(rows[block, "average", "true"]["mean"])
                    self.assertAlmostEqual(float(average["share_of_true_mean"]), share, delta=0.01)
        self.assertGreater(len(set(published) & set(rows)), 200)

    def test_gains_follow_from_the_results(self) -> None:
        average = {(row["block"], row["method"]): float(row["mean"]) for row in read(TABLES / "results_by_pattern.csv") if row["delay_pattern"] == "average"}
        for row in read(TABLES / "gains.csv"):
            ours, baseline = average[row["block"], row["method"]], average[row["block"], row["baseline"]]
            self.assertAlmostEqual(float(row["mean"]), ours - baseline, delta=1e-3)
            self.assertAlmostEqual(float(row["relative_percent"]), 100 * (ours / baseline - 1), delta=0.02)
            self.assertLess(float(row["ci95_low"]), float(row["ci95_high"]))

    def test_age_error_cost_matches_the_published_summaries(self) -> None:
        published = {("hopper", row["scenario"], row["offset"]): float(row["mean"]) for row in read(RESULTS / "E1" / "offset_summary" / "absolute.csv")}
        published.update({(row["task"], row["scenario"], row["offset"]): float(row["mean"])
                          for row in read(RESULTS / "E6" / "calibration" / "absolute.csv") if row["task"] == "walker2d"})
        checked = 0
        for row in read(TABLES / "age_error_cost.csv"):
            means = [published.get((row["robot"], pattern, row["age_error_steps"])) for pattern in row["delay_patterns"].split("|")]
            if None not in means:  # the exact age on Hopper comes from other runs
                self.assertAlmostEqual(float(row["mean"]), sum(means) / 2, delta=1e-3)
                checked += 1
        self.assertGreaterEqual(checked, 7)
        clipped = {(row["scenario"], row["offset"]): float(row["fully_clipped_fraction"])
                   for row in read(RESULTS / "E1" / "offset_summary" / "offset_diagnostics.csv")}
        for (pattern, offset), share in clipped.items():  # "An age cannot be negative": only drift on the new side is affected
            self.assertEqual(share > 0, pattern == "drifting_to_long_delay" and int(offset) < 0)

    def test_computed_lean_follows_from_the_costs(self) -> None:
        average = {(row["block"], row["method"]): float(row["mean"]) for row in read(TABLES / "results_by_pattern.csv") if row["delay_pattern"] == "average"}
        for row in read(TABLES / "computed_lean.csv"):
            new, old, lean = (float(row[key]) for key in ("cost_too_new_percent", "cost_too_old_percent", "computed_lean"))
            self.assertLessEqual(abs(new / (new + old) - lean), 0.025)  # rounded to 0.05
            block = f"second_{row['robot']}"
            for rule in ("computed", "old_side"):
                self.assertAlmostEqual(float(row[f"{rule}_gain_percent_mean"]), 100 * (average[block, rule] / average[block, "averaging"] - 1), delta=0.02)

    def test_lean_sweep_matches_its_sources(self) -> None:
        published: dict = {}
        for row in read(RESULTS / "E2" / "absolute.csv"):
            if row["scenario"] in figure_data.STOCHASTIC and row["method_id"] in ("upper_quantile", "in_order_age"):
                published.setdefault((row["tau"], row["alpha"]), []).append(float(row["mean"]))
        ages = read(TABLES / "age_hit_rate.csv")
        for row in read(TABLES / "lean_sweep.csv"):
            means = published["", ""] if row["alpha"] == "1.0" else published[row["memory_tau"], row["alpha"]]
            self.assertAlmostEqual(float(row["mean"]), sum(means) / 6, delta=1e-3)
            shares = [float(row[f"{part}_percent"]) for part in ("exact", "too_new", "too_old")]
            self.assertAlmostEqual(sum(shares), 100, places=3)
            if row["alpha"] == "1.0":  # the oldest-age rule, scored on the same replays as Fig. 3a
                for share, part in zip(shares, ("hit", "under", "over"), strict=True):
                    self.assertAlmostEqual(share, 100 * sum(float(item[f"in_order_{part}"]) for item in ages) / 6, places=3)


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
        cls.details = " ".join((ROOT / "docs" / "EXPERIMENT_DETAILS.md").read_text(encoding="utf-8").split())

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
        self.assertIn(f"by {min(gaps):.0f} to {max(gaps):.0f} points", self.details)

    def test_win_counts_in_the_text(self) -> None:
        pairs = self.pairs("archived_return").values()
        oldest, averaging = (sum(pair["upper_quantile"] > pair[other] for pair in pairs) for other in ("in_order_age", "full_hazard"))
        self.assertIn(f"in {averaging} of the 60 runs against averaging and in {oldest} against the oldest age", self.details)

    def test_age_statements_in_the_text(self) -> None:
        lengths = self.episode["lengths"]
        first = min(lengths.values())
        self.assertEqual(first, lengths["full_hazard"])
        self.assertIn(f"The averaging robot falls at step {first}, and ours falls {lengths['upper_quantile'] - first} steps later", self.text)
        self.assertIn(f"falls at step {lengths['in_order_age']}, {lengths['in_order_age'] - lengths['upper_quantile']} steps after ours", self.details)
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
        self.assertIn("For the next hundred steps, it takes most new observations to be newer than they are", self.text)
        self.assertIn("Our rule makes this mistake only once, by a single step", self.text)
        after_jump = [error for step, error in errors["full_hazard"].items() if 250 < step <= 350]
        self.assertGreater(sum(error < -0.5 for error in after_jump) / len(after_jump), 0.8)
        self.assertIn("shows each robot 15 steps after its fall, and the label gives the step of the fall", self.text)
        for method in ("full_hazard", "upper_quantile"):
            self.assertEqual(self.episode["fall_steps"][method], lengths[method] + 15)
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
