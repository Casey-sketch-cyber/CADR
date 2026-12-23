"""Every number in the result tables of the manuscript matches the published result files.

Table A1 is the exception: scripts/revision/age_posterior_check.py simulates it.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "revision"
FIGURE_TABLES = ROOT / "paper" / "figures" / "source_tables"
TEX = (ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")

SCENARIOS = {
    "Clean delay 0": "clean_delay_0", "Fixed delay 1": "fixed_delay_1", "Fixed delay 2": "fixed_delay_2",
    "Fixed delay 4": "fixed_delay_4", "Fixed delay 8": "fixed_delay_8", "Fixed delay 16": "fixed_delay_16",
    "IID in-support": "iid_in_support", "Markov switching": "markov_switching",
    "Changepoint (in)": "changepoint_in_support", "Drifting delay": "drifting_to_long_delay",
    "OOD support shift": "ood_support_shift", "OOD changepoint": "ood_changepoint", "OOD drifting": "ood_drifting"}
PRIORITY = ("markov_switching", "drifting_to_long_delay", "ood_support_shift", "ood_changepoint")
METHODS = ("direct", "full_hazard", "in_order_age", "upper_quantile", "cadr_oracle_age")
BASELINES = ("direct", "full_hazard", "in_order_age")
TABLE = r"\\begin\{(?:sideways)?table\*?\}.*?\\end\{(?:sideways)?table\*?\}"


def table(label: str) -> list[list[str]]:
    block = next(found for found in re.findall(TABLE, TEX, re.S) if f"\\label{{{label}}}" in found)
    body = block[block.index(r"\midrule"):block.index(r"\botrule")].replace(r"\midrule", "")
    rows = [line.strip() for line in re.split(r"\\\\(?:\[\d+pt\])?\s*\n", body)]
    return [[cell.strip() for cell in row.split("&")] for row in rows if row]


def printed(*cells: str) -> list[str]:
    text = " ".join(cells)
    text = re.sub(r"\^\{\\mathrm\{a\}\}|\$\^\*\$", "", text)
    text = re.sub(r"\\textbf\{([^}]*)\}", r"\1", text)
    text = re.sub(r"[$\\%/]", " ", text.replace("{,}", "").replace("$-$", "-").replace("$+$", "+"))
    return re.findall(r"[-+]?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text))


def scenario(cell: str) -> str:
    return SCENARIOS[re.sub(r"\$\^.*?\$", "", cell).strip()]


def load(path: str | Path) -> list[dict]:
    with (RESULTS / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def one(rows: list[dict], **where: str) -> dict:
    hits = [row for row in rows if all(row[key] == value for key, value in where.items())]
    if len(hits) != 1:
        raise AssertionError(f"{len(hits)} rows for {where}")
    return hits[0]


def interval(row: dict, key: str = "mean") -> list[str]:
    return [row[key], row["ci95_low"], row["ci95_high"]]


class PaperTablesTest(unittest.TestCase):
    def check(self, where: str, shown: list[str], actual: list) -> None:
        with self.subTest(where):
            self.assertEqual(len(shown), len(actual), f"{shown} against {actual}")
            for text, value in zip(shown, actual):
                digits = len(text.split(".")[1]) if "." in text else 0
                self.assertLessEqual(abs(float(text) - float(value)), 0.5 * 10 ** -digits + 1e-9, f"{text} against {value}")

    def test_diagnostics(self) -> None:
        paired, held_out = load("T6/paired_hopper.csv"), load("E3/paired.csv")
        offsets = load("E1/offset_summary/paired.csv")
        rows = [row for row in table("tab:mechanisms") if "hit rate" not in row[2].lower()]
        self.assertEqual(len(rows), 13)
        for row in rows:
            name, contrast = scenario(row[1]), row[2]
            if "MAP(48)" in contrast:
                actual = interval(one(held_out, scenario=name, hypothesis="H3"))
            elif "Offset" in contrast:
                size = "2" if "-2" in contrast else "1"
                actual = interval(one(offsets, scenario=name, offset_left=f"-{size}", offset_right=size))
            else:
                key = "censoring" if "No-Censoring" in contrast else "hazard_vs_in_order"
                actual = interval(one(paired, scenario=name, contrast=key, endpoint="raw_return"), "delta")
            self.check(f"{name}: {contrast}", printed(row[3]), actual)

    def test_hit_rates(self) -> None:
        rules, sweep = load(FIGURE_TABLES / "age_hit_rate.csv"), load(FIGURE_TABLES / "forgetting_sweep.csv")
        rows = [row for row in table("tab:mechanisms") if "hit rate" in row[2].lower()]
        self.assertEqual(len(rows), 5)
        for row in rows:
            name, shown = scenario(row[1]), printed(row[3])
            if row[2].startswith("Mode"):
                rates = one(rules, scenario=name)
                self.check(row[2], shown, [100 * float(rates[key]) for key in ("posterior_mode_hit", "in_order_hit")])
                continue
            settings = {item["tau"]: item for item in sweep if item["scenario"] == name}
            memory = re.findall(r"tau = (\d+)", row[2])
            actual = [100 * float(settings[tau]["posterior_mode_hit"]) for tau in memory]
            self.check(row[2], shown, actual if len(memory) == 2 else [*actual, settings[memory[0]]["bias_steps_alpha_060"]])

    def test_held_out_hopper(self) -> None:
        absolute, paired, stages = (load(f"E3/{name}.csv") for name in ("absolute", "paired", "decomposition"))

        def mean(name: str, method: str) -> str:
            return one(absolute, scenario=name, method=method, tau="12" if method == "upper_quantile" else "48")["mean"]

        for row in table("tab:hopper_holdout"):
            name = scenario(row[0])
            self.check(f"{name}: returns", printed(*row[1:5]), [mean(name, method) for method in METHODS[:4]])
            for cell, baseline in zip(row[5:7], ("in_order_age", "full_hazard")):
                self.check(f"{name}: {baseline}", printed(cell), interval(one(
                    paired, scenario=name, method="upper_quantile", baseline_method=baseline, baseline_tau="48")))
        for row in table("tab:app_hopper_full"):
            name = scenario(row[0])
            self.check(f"{name}: all returns", printed(*row[1:6]), [mean(name, method) for method in METHODS])
            self.check(f"{name}: stages", printed(*row[6:9]),
                       [one(stages, scenario=name, stage=stage)["delta_mean"] for stage in "234"])

    def test_transfer(self) -> None:
        rows, pooled, paired = table("tab:transfer"), load("E4/pooled.csv"), load("E4/paired.csv")
        scales, manipulation = load("E5/paired_by_scale.csv"), load("StackCube_v2/main/pooled.csv")
        for row, scale in zip(rows[:2], ("native", "x4")):
            for cell, baseline in zip(row[2:5], BASELINES):
                self.check(f"{scale}: {baseline}", printed(cell), interval(
                    one(scales, scale=scale, method="upper_quantile", baseline=baseline), "mean_raw_return"))
        for row, task in zip(rows[2:4], ("walker2d", "halfcheetah")):
            gains = [float(one(paired, task=task, scenario=name, method="upper_quantile", baseline="direct")["mean"])
                     for name in PRIORITY]
            self.check(f"{task}: range", printed(row[2]), [min(gains), max(gains)])
            for cell, baseline in zip(row[3:5], BASELINES[1:]):
                self.check(f"{task}: {baseline}", printed(cell), interval(
                    one(pooled, task=task, method="upper_quantile", baseline=baseline)))
        for cell, baseline in zip(rows[4][2:5], BASELINES):
            self.check(f"stackcube: {baseline}", printed(cell), interval(one(
                manipulation, method="upper_quantile", baseline=baseline, endpoint="mean_success_occupancy")))

    def test_locomotion_by_scenario(self) -> None:
        absolute, paired, task = load("E4/absolute.csv"), load("E4/paired.csv"), ""
        for row in table("tab:app_cross_loco"):
            task, name = row[0].lower() or task, scenario(row[1])
            self.check(f"{task} {name}", printed(*row[2:7]), [
                one(absolute, task=task, scenario=name, method=method, endpoint="mean_return")["mean"] for method in METHODS])
            self.check(f"{task} {name}: direct", printed(row[7]), interval(
                one(paired, task=task, scenario=name, method="upper_quantile", baseline="direct")))

    def test_stackcube_by_scenario(self) -> None:
        absolute, endpoint = load("StackCube_v2/main/absolute.csv"), ""
        names = {"Mean success": "mean_success_occupancy", "Success at end": "success_at_end_rate",
                 "Success once": "success_once_rate", "Post-change": "mean_post_change_success_occupancy"}
        for row in table("tab:app_stackcube"):
            endpoint = next((value for key, value in names.items() if key in row[0]), endpoint)
            for cell, method in zip(row[2:7], METHODS):
                if cell != "---":
                    self.check(f"{endpoint} {row[1]} {method}", printed(cell), [
                        one(absolute, scenario=scenario(row[1]), method=method, endpoint=endpoint)["mean"]])

    def test_traces(self) -> None:
        delays, paired, trace = load("E5/trace_distribution.csv"), load("E5/paired_by_trace.csv"), ""
        for row in table("tab:app_traces"):
            found = re.search(r"texttt\{(.*?)\}", row[0])
            trace = found.group(1).replace("\\_", "_") if found else trace
            scale = "native" if row[1] == "Native" else "x4"
            delay = one(delays, trace=trace, scale=scale)
            self.check(f"{trace} {scale}: delays", printed(*row[2:5]), [delay[key] for key in (
                "p50_delay_steps", "p95_delay_steps", "max_delay_steps", "pct_delay_zero", "pct_out_of_order_arrivals")])
            gains = [one(paired, trace=trace, scale=scale, method="upper_quantile", baseline=baseline) for baseline in BASELINES]
            self.check(f"{trace} {scale}: gains", printed(*row[5:8]),
                       [gains[0]["mean_raw_return"], gains[1]["mean_raw_return"], *interval(gains[2], "mean_raw_return")])

    def test_calibration(self) -> None:
        costs, pooled = load("E6/calibration/costs.csv"), load("E6/holdout/pooled.csv")
        manipulation = [row for row in load("StackCube_v2/e6/holdout/pooled.csv") if row["endpoint"] == "mean_success_occupancy"]
        scenes = load("StackCube_v2/e6/calibration/scene_costs.csv")
        calibration = json.loads((RESULTS / "StackCube_v2" / "e6" / "calibration" / "calibration.json").read_text(encoding="utf-8"))
        for row in table("tab:calibration"):
            task = row[0].split()[0].lower()
            if task == "stackcube":
                held_out, slow = manipulation, "full_hazard_24"
                cost = [sum(float(item["cost_pp"]) for item in scenes if item["direction"] == side) / 2 for side in ("under", "over")]
                alpha = calibration["alpha"]
            else:
                held_out, slow = [item for item in pooled if item["task"] == task and item["scenario"] == "priority_pooled"], "full_hazard_48"
                local = one(costs, task=task, scenario="equal_weight_mean")
                cost, alpha = [local["under_cost"], local["over_cost"]], local["alpha"]
            self.check(f"{task}: alpha and costs", printed(row[2], row[1]), [alpha, *cost])
            for cell, baseline in zip(row[3:6], ("upper_quantile_090", slow, "in_order_age")):
                self.check(f"{task}: {baseline}", printed(cell), interval(
                    one(held_out, method="upper_quantile_calibrated", baseline=baseline)))

    def test_selection_grid(self) -> None:
        grid = json.loads((RESULTS / "E2" / "selection.json").read_text(encoding="utf-8"))["ranked_grid"]
        rows = table("tab:app_grid")
        self.assertEqual(len(rows), len(grid))
        for row, item in zip(rows, grid):
            self.check(f"rank {item['rank']}", printed(*row[1:5]), [
                item["tau"], item["alpha"], item["mean_paired_return_delta"], item["worst_scene_delta"]["mean_paired_return_delta"]])
            self.assertEqual(row[5].startswith("Passed"), item["feasible"])

    def test_pickcube(self) -> None:
        absolute, name = load("T6/absolute_pickcube.csv"), ""
        endpoints = {"Success once": "success_once", "Success occupancy": "success_occupancy",
                     "Post-change occupancy": "post_change_success_occupancy"}
        for row in table("tab:app_pickcube"):
            name = scenario(row[0]) if row[0] else name
            endpoint = endpoints[row[1].split(" (")[0]]
            self.check(f"{name} {endpoint}", printed(*row[2:6]), [
                one(absolute, scenario=name, endpoint=endpoint, method=method)["score"]
                for method in (*BASELINES, "cadr_oracle_age")])

    def test_runtime(self) -> None:
        rows = {"Walker2d": load("E4/timing.csv"), "StackCube": load("StackCube_v2/main/timing.csv")}
        task = ""
        for row in table("tab:app_timing"):
            task = row[0].split()[0] if row[0] else task
            for cell, method in zip(row[2:6], METHODS):
                if cell != "---":
                    timing = one(rows[task], task=task.lower(), scenario=scenario(row[1]), method=method, scope="controller.act")
                    self.check(f"{task} {row[1]} {method}", printed(cell), [timing["p50_ms"], timing["p95_ms"]])


if __name__ == "__main__":
    unittest.main()
