"""Table 1, every number in the running text and the tables of the details document match the result files."""

from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "revision"))
import write_experiment_details as details  # noqa: E402

TABLES = ROOT / "paper" / "figures" / "source_tables"
TEX = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")
MAIN = TEX[TEX.index("\\abstract{"):TEX.index("\\backmatter")]
RULES = {"No compensation": "none", "Averaging": "averaging", "Oldest age": "oldest", "Old side (ours)": "old_side",
         "True age (reference)": "true"}


def load(name: str, folder: Path = TABLES) -> list[dict]:
    with (folder / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def shown(value: float | str, digits: int = 0) -> str:
    """A number as the paper prints it: rounded half up, with {,} between thousands."""
    return f"{Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP):,}".replace(",", "{,}")


RESULTS = {(row["block"], row["delay_pattern"], row["method"]): row for row in load("results_by_pattern.csv")}
GAINS = {(row["block"], row["baseline"]): row for row in load("gains.csv")}
LEAN = {(row["memory_tau"], row["alpha"]): {key: float(value) for key, value in row.items()} for row in load("lean_sweep.csv")}
COMPUTED = {row["robot"]: row for row in load("computed_lean.csv")}


def average(block: str, method: str, key: str = "mean") -> float:
    return float(RESULTS[block, "average", method][key])


def gain(block: str, baseline: str = "averaging") -> str:
    return shown(GAINS[block, baseline]["relative_percent"])


class PaperNumbersTest(unittest.TestCase):
    def test_table_1(self) -> None:
        block = re.search(r"\\label\{tab:average\}(.*?)\\end\{tabular\*\}", TEX, re.S)[1]
        rows = [[cell.strip() for cell in row.split("&")] for row in re.split(r"\\\\", block) if row.count("&") == 5]
        rows = {re.sub(r"\\midrule\s*", "", row[0]).strip(): row[1:] for row in rows}
        self.assertLessEqual(set(RULES), set(rows))
        columns = (("hopper", "mean", 0), ("hopper", "finished_mean", 0), ("walker2d", "mean", 0), ("walker2d", "finished_mean", 0),
                   ("stackcube", "mean", 1))
        for index, (robot, key, digits) in enumerate(columns):
            values = {rule: average(robot, method, key) for rule, method in RULES.items()}
            best = max((rule for rule in RULES if RULES[rule] != "true"), key=values.get)
            for rule, value in values.items():
                expected = shown(value, digits)
                with self.subTest(f"{rule}, {robot} {key}"):
                    self.assertEqual(rows[rule][index], f"\\textbf{{{expected}}}" if rule == best else expected)

    def test_numbers_in_the_text(self) -> None:
        ages = load("age_hit_rate.csv")
        exact = {rule: 100 * sum(float(row[f"{rule}_hit"]) for row in ages) / len(ages) for rule in ("posterior_mode", "in_order")}
        cost = {(row["robot"], row["age_error_steps"]): float(row["finished_mean"]) for row in load("age_error_cost.csv")}
        crude, likely = (shown(GAINS["hopper_all_policies", rule]["relative_percent"]) for rule in ("averaging", "likely_long"))
        low, high = LEAN["12", "0.6"], LEAN["12", "0.9"]
        computed = sorted(float(row["computed_gain_percent_mean"]) for row in COMPUTED.values())
        fixed = sorted(float(row["old_side_gain_percent_mean"]) for row in COMPUTED.values())
        finished = {(block, method): shown(average(block, method, "finished_mean"))
                    for block in ("hopper", "networks_x4") for method in ("averaging", "oldest", "old_side")}
        statements = (
            # abstract and introduction
            f"raised the return of the hopping robot by {gain('hopper')}\\% over averaging and the share of runs finished without a fall "
            f"from {finished['hopper', 'averaging']}\\% to {finished['hopper', 'old_side']}\\%",
            f"stretched fourfold, its gain over averaging reached {gain('networks_x4')}\\%",
            f"Its return was {crude}\\% higher than with averaging, and {likely}\\% higher than when the robot acted on the most likely age",
            f"raised the return by {gain('hopper')}\\% over averaging",
            f"improved on averaging by {gain('networks_recorded')}\\%, and by {gain('networks_x4')}\\% when the delays were stretched fourfold",
            # why the better guess loses
            f"exactly right for {shown(exact['posterior_mode'])}\\% of the new observations, whereas the oldest possible age is right for only "
            f"{shown(exact['in_order'])}\\%",
            f"simply acting on the oldest possible age raises the return by {likely}\\% and {crude}\\%",
            f"{shown(cost['walker2d', '-1'])}\\% of its runs were finished when the age was one step too new and "
            f"{shown(cost['walker2d', '1'])}\\% when it was one step too old",
            # the lean that follows from the costs
            f"gives $\\alpha \\approx {float(COMPUTED['hopper']['computed_lean']):g}$ for the hopping robot and "
            f"${float(COMPUTED['walker2d']['computed_lean']):g}$ for the walking robot",
            f"so $\\alpha \\approx {float(COMPUTED['stackcube']['computed_lean']):g}$",
            # experiments
            f"improves on averaging by {gain('hopper')}\\% and reaches {shown(average('hopper', 'old_side', 'share_of_true_mean'))}\\% of the "
            "performance with the true age",
            f"improves on averaging by {gain('walker2d')}\\% and {gain('stackcube')}\\%",
            f"beats the oldest-age rule, by {gain('hopper', 'oldest')}\\% on average",
            f"finishes {finished['hopper', 'old_side']}\\% of its runs without a fall, compared with {finished['hopper', 'averaging']}\\% for "
            f"averaging and {finished['hopper', 'oldest']}\\% for the oldest age",
            f"the gain of our rule is {gain('networks_recorded')}\\%",
            f"the gain reaches {gain('networks_x4')}\\%, and the robot finishes {finished['networks_x4', 'old_side']}\\% of its runs without a fall "
            f"instead of {finished['networks_x4', 'averaging']}\\%",
            f"in {shown(high['exact_percent'])}\\% of the cases instead of {shown(low['exact_percent'])}\\%. "
            f"Yet the return rises by {shown(100 * (high['mean'] / low['mean'] - 1))}\\%",
            f"by {shown(computed[0])} to {shown(computed[-1])}\\% (Fig.~\\ref{{fig:ablation}}c)",
            f"With $\\alpha = 0.9$ the gains are {shown(fixed[0])} to {shown(fixed[-1])}\\%",
        )
        for statement in statements:
            with self.subTest(statement):
                self.assertIn(statement, MAIN)
        self.assertEqual(len(re.findall(r"\d\\%", re.sub(r"%.*", "", MAIN.replace("\\%", "\\PCT")).replace("\\PCT", "\\%"))),
                         sum(len(re.findall(r"\d\\%", statement)) for statement in statements) + 1,  # + 1: 95% intervals in a caption
                         "a percentage in the text is not checked here")

    def test_words_for_numbers_in_the_text(self) -> None:
        cost = {(row["robot"], row["age_error_steps"]): float(row["finished_mean"]) for row in load("age_error_cost.csv")}
        self.assertLess(cost["hopper", "-1"], 5)  # "almost every run ended in a fall"
        self.assertAlmostEqual(cost["hopper", "1"], 200 / 3, delta=2)  # "two out of three"
        self.assertGreater(cost["hopper", "0"], 90)  # "nearly all of its runs"
        self.assertLess(cost["hopper", "2"], 5)  # "two steps too old ended almost every run as well"
        ages = load("age_hit_rate.csv")
        shares = {part: 100 * sum(float(row[f"posterior_mode_{part}"]) for row in ages) / len(ages) for part in ("hit", "under", "over")}
        self.assertAlmostEqual(shares["hit"], 75, delta=1)  # "three out of four"
        self.assertAlmostEqual(shares["under"], shares["over"], delta=1)  # "half of its mistakes fall on the new side"
        self.assertAlmostEqual(shares["under"], 100 / 8, delta=1)  # "about one new observation in eight"
        self.assertLess(LEAN["12", "0.9"]["too_new_percent"], 1)  # "almost never acts on an age that is too new"
        self.assertEqual(LEAN["12", "1.0"]["too_new_percent"], 0)
        self.assertAlmostEqual(LEAN["12", "1.0"]["too_old_percent"], 47.5, delta=1.5)  # "nearly half of its guesses are then too old"
        arm = COMPUTED["stackcube"]
        self.assertAlmostEqual(float(arm["cost_too_new_percent"]), float(arm["cost_too_old_percent"]), delta=2)  # "about the same"

    def test_rankings_in_the_text(self) -> None:
        for robot in ("hopper", "walker2d", "stackcube"):  # "The order is the same on every robot"
            scores = [average(robot, method) for method in ("none", "averaging", "oldest", "old_side")]
            self.assertEqual(scores, sorted(scores))
            second = {method: average(f"second_{robot}", method) for method in ("averaging", "averaging_short", "oldest", "computed", "old_side")}
            self.assertEqual(max(second, key=second.get), "old_side")  # "our rule came first again on all three robots"
            self.assertGreater(float(GAINS[f"second_{robot}", "averaging"]["ci95_low"]), 0)  # "its gain over averaging was clear on each of them"
            first = float(GAINS[robot, "averaging"]["ci95_low"])  # "on StackCube the gain over averaging lies within the uncertainty of the runs"
            self.assertTrue(first < 0 if robot == "stackcube" else first > 0)
            self.assertGreater(float(COMPUTED[robot]["computed_gain_percent_ci95_low"]), 0)  # "these values beat averaging on all three robots"
            between = GAINS[f"second_{robot}", "computed"]
            self.assertLess(float(between["ci95_low"]), 0)  # "within the uncertainty of the runs"
            self.assertGreater(float(between["ci95_high"]), 0)
        for pattern in ("iid_in_support", "markov_switching", "changepoint_in_support", "drifting_to_long_delay", "ood_support_shift", "ood_changepoint"):
            scores = {method: float(RESULTS["hopper", pattern, method]["mean"])
                      for method in ("none", "averaging", "averaging_short", "likely", "oldest", "old_side")}
            self.assertEqual(max(scores, key=scores.get), "old_side", pattern)  # "the best rule under all six delay patterns"
        for rule in ("averaging", "likely_long"):  # the crude rule beats both ways of using the estimate
            self.assertGreater(float(GAINS["hopper_all_policies", rule]["ci95_low"]), 0)
        for block in ("networks_recorded", "networks_x4"):  # "Without them, both gains are slightly larger"
            every, others = (float(GAINS[name, "averaging"]["relative_percent"]) for name in (block, f"{block}_holdout"))
            self.assertTrue(every < others < every + 1)
        for row in load("E5/paired_by_trace.csv", ROOT / "results" / "revision"):
            if row["scale"] == "native" and row["trace"] != "wifi_gateway" and row["baseline"] == "full_hazard":
                if row["method"] in ("in_order_age", "upper_quantile"):  # "On the other four networks, leaning to the old side clearly beats averaging"
                    self.assertGreater(float(row["ci95_low"]), 0)
        for memory in ("8", "12", "48"):  # "peaks", "drops again"
            returns = [LEAN[memory, alpha]["mean"] for alpha in ("0.6", "0.75", "0.9", "1.0")]
            exact = [LEAN[memory, alpha]["exact_percent"] for alpha in ("0.6", "0.75", "0.9", "1.0")]
            self.assertEqual(max(returns), returns[2])
            self.assertEqual(returns[:3], sorted(returns[:3]))
            self.assertEqual(exact, sorted(exact, reverse=True))
        self.assertEqual(max(LEAN, key=lambda key: LEAN[key]["mean"]), ("12", "0.9"))

    def test_runtime(self) -> None:
        rows = [row for row in load("E4/timing.csv", ROOT / "results" / "revision") if row["task"] == "walker2d" and row["scope"] == "controller.act"
                and row["scenario"] in details.FOUR]
        median = {method: sorted(float(row["p50_ms"]) for row in rows if row["method"] == method) for method in ("upper_quantile", "full_hazard")}
        self.assertEqual(len(median["upper_quantile"]), 4)
        self.assertIn(f"the median time for one decision is between {median['upper_quantile'][0]:.0f} and {median['upper_quantile'][-1]:.0f}\\,ms", MAIN)
        for ours, averaging in zip(median["upper_quantile"], median["full_hazard"], strict=True):  # "about the same as for averaging"
            self.assertLess(abs(ours / averaging - 1), 0.35)

    def test_details_document_is_up_to_date(self) -> None:
        text = details.DOCUMENT.read_text(encoding="utf-8")
        self.assertEqual(details.render(text), text, "run scripts/revision/write_experiment_details.py")


class PaperStyleTest(unittest.TestCase):
    """The rules that the authors set for this paper: plain words, no routine statistics in the text."""

    def test_abstract_length(self) -> None:
        abstract = re.search(r"\\abstract\{(.*?)\}\n", TEX, re.S)[1]
        self.assertTrue(150 <= len(abstract.split()) <= 250, len(abstract.split()))
        self.assertNotIn("\\cite", abstract)

    def test_no_internal_labels_or_routine_statistics(self) -> None:
        for word in ("posterior", "hazard", "oracle", "regime", "OOD", "Post-Avg", "In-Order", "HalfCheetah", "bootstrap", "prespecified",
                     "Rüger", "novel", "for the first time"):
            self.assertIsNone(re.search(rf"\b{re.escape(word)}\b", MAIN, re.I), word)
        self.assertIsNone(re.search(r"\[[-+$]*\d[\d.,{}]*\s*,\s*[-+$]*\d", MAIN), "an interval in brackets")
        self.assertIsNone(re.search(r"seeds? \d", MAIN))

    def test_every_reference_is_cited_and_known(self) -> None:
        entries = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "paper" / "references.bib").read_text(encoding="utf-8"), re.M))
        cited = {key.strip() for group in re.findall(r"\\cite\{([^}]*)\}", TEX) for key in group.split(",")}
        self.assertEqual(entries, cited)

    def test_every_figure_and_table_is_discussed(self) -> None:
        labels = set(re.findall(r"\\label\{((?:fig|tab|alg):[^}]*)\}", TEX))
        self.assertEqual(labels, {label for label in labels if f"\\ref{{{label}}}" in TEX})
        for name in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", TEX):
            self.assertTrue((ROOT / "paper" / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
