"""Fill the tables of docs/EXPERIMENT_DETAILS.md from the published result files.

Every table stands between the comments <!-- table: NAME --> and <!-- end -->. The text around the tables is written by
hand. Methods and delay patterns carry the names that the paper uses.

Usage:
  python scripts/revision/write_experiment_details.py [--check]
"""

from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "revision"
SOURCE = ROOT / "paper" / "figures" / "source_tables"
DOCUMENT = ROOT / "docs" / "EXPERIMENT_DETAILS.md"

RULES = {"none": "No compensation", "averaging": "Averaging", "averaging_short": "Averaging, short memory",
         "likely": "Most likely age", "likely_long": "Most likely age, long memory", "oldest": "Oldest age", "computed": "Old side, computed \N{GREEK SMALL LETTER ALPHA}",
         "old_side": "Old side (ours)", "true": "True age"}
CODE = {"none": "direct", "averaging": "full_hazard", "oldest": "in_order_age", "old_side": "upper_quantile", "true": "cadr_oracle_age"}
PATTERNS = {"clean_delay_0": "No delay", "fixed_delay_1": "Constant, 1 step", "fixed_delay_2": "Constant, 2 steps",
            "fixed_delay_4": "Constant, 4 steps", "fixed_delay_8": "Constant, 8 steps", "fixed_delay_16": "Constant, 16 steps",
            "iid_in_support": "Jitter", "markov_switching": "Switching", "changepoint_in_support": "Small jump",
            "drifting_to_long_delay": "Drift", "ood_drifting": "Drift", "ood_support_shift": "Long delay",
            "ood_changepoint": "Large jump", "average": "**Average**", "equal_weight_mean": "**Average**"}
NETWORKS = {"wifi_gateway": "WiFi, gateway", "wifi_internet": "WiFi, internet", "5g_tmobile": "5G, T-Mobile", "5g_atnt": "5G, AT&T",
            "5g_verizon": "5G, Verizon"}
ROBOTS = {"hopper": "Hopper", "walker2d": "Walker2d", "halfcheetah": "HalfCheetah", "stackcube": "StackCube"}
FOUR = ("markov_switching", "drifting_to_long_delay", "ood_support_shift", "ood_changepoint")


def load(path: str, folder: Path = RESULTS) -> list[dict]:
    with (folder / path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def one(rows: list[dict], **where: str) -> dict:
    hits = [row for row in rows if all(row[key] == value for key, value in where.items())]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} rows for {where}")
    return hits[0]


def number(value: str | float, digits: int = 0, sign: bool = False) -> str:
    """Rounded half up, as in the tables of the paper."""
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{rounded:{'+' if sign else ''},}".replace("-", "\N{MINUS SIGN}")


def estimate(row: dict, key: str = "mean", digits: int = 0, sign: bool = False, prefix: str = "") -> str:
    """Mean and 95% interval."""
    low, high = (number(row[f"{prefix}ci95_{side}"], digits, sign) for side in ("low", "high"))
    return f"{number(row[prefix + key], digits, sign)} [{low}, {high}]"


def table(header: list[str], rows: list[list[str]], names: int = 1) -> list[str]:
    """Markdown table whose first `names` columns hold text and are left-aligned."""
    align = ["---"] * names + ["---:"] * (len(header) - names)
    return ["| " + " | ".join(cells) + " |" for cells in (header, align, *rows)]


def pattern_name(name: str) -> str:
    network = re.fullmatch(r"(.+)_(native|x4)", name)
    return NETWORKS[network[1]] if network else PATTERNS[name]


def by_pattern(block: str, value: str = "mean", digits: int = 0) -> list[str]:
    """Every rule under every delay pattern. value: mean, or finished for the share of runs without a fall."""
    rows = [row for row in load("results_by_pattern.csv", SOURCE) if row["block"] == block]
    rules = [rule for rule in RULES if any(row["method"] == rule for row in rows)]
    prefix = "" if value == "mean" else "finished_"
    return table(["Delay pattern", *(RULES[rule] for rule in rules)], [
        [pattern_name(pattern), *(estimate(one(rows, delay_pattern=pattern, method=rule), digits=digits, prefix=prefix) for rule in rules)]
        for pattern in dict.fromkeys(row["delay_pattern"] for row in rows)])


def gains() -> list[str]:
    names = {"hopper": "Hopper", "walker2d": "Walker2d", "stackcube": "StackCube (points)", "networks_recorded": "Hopper, recorded networks",
             "networks_recorded_holdout": "Hopper, recorded networks, policies 103\N{EN DASH}105",
             "networks_x4": "Hopper, networks stretched fourfold",
             "networks_x4_holdout": "Hopper, networks stretched fourfold, policies 103\N{EN DASH}105",
             "second_hopper": "Hopper, second evaluation",
             "second_walker2d": "Walker2d, second evaluation", "second_stackcube": "StackCube, second evaluation (points)"}
    rows = []
    for row in load("gains.csv", SOURCE):
        if row["block"] in names:
            digits = 2 if "stackcube" in row["block"] else 0
            rows.append([names[row["block"]], RULES[row["baseline"]], estimate(row, digits=digits, sign=True),
                         f"{number(row['relative_percent'], 1, True)}%",
                         estimate(row, digits=1, sign=True, prefix="finished_") if row["finished_mean"] else "\N{EN DASH}"])
    return table(["Test", "Compared with", "Gain of our rule", "Relative", "Finished runs (points)"], rows, names=2)


def crude_rule() -> list[str]:
    """What the oldest age gains over the two ordinary ways of using the estimate, with all five policies."""
    rows = [one(load("gains.csv", SOURCE), block="hopper_all_policies", baseline=rule) for rule in ("likely_long", "averaging")]
    return table(["Compared with", "Gain of the oldest age", "Relative", "Finished runs (points)"], [
        [RULES[row["baseline"]], estimate(row, sign=True), f"{number(row['relative_percent'], 1, True)}%",
         estimate(row, digits=1, sign=True, prefix="finished_")] for row in rows])


def constant_delays() -> list[str]:
    rules = {"Averaging": ("full_hazard", "48"), "Averaging, short memory": ("full_hazard", "12"), "Most likely age": ("ack_map_hazard", "12"),
             "Oldest age": ("in_order_age", "48"), "Old side (ours)": ("upper_quantile", "12"), "True age": ("cadr_oracle_age", "48")}
    rows = load("E3/absolute.csv")
    return table(["Delay pattern", *rules], [
        [PATTERNS[name], *(number(one(rows, scenario=name, method=method, tau=tau)["mean"]) for method, tau in rules.values())]
        for name in ("clean_delay_0", "fixed_delay_1", "fixed_delay_2", "fixed_delay_4", "fixed_delay_8", "fixed_delay_16")])


def wrong_age() -> list[str]:
    rows = load("age_error_cost.csv", SOURCE)
    steps = {"-2": "2 too new", "-1": "1 too new", "0": "exact", "1": "1 too old", "2": "2 too old"}
    return table(["Robot", "Measure", *steps.values()], [
        [ROBOTS[robot], label, *(estimate(cell, prefix=prefix) if (cell := next(
            (row for row in rows if row["robot"] == robot and row["age_error_steps"] == step), None)) else "\N{EN DASH}" for step in steps)]
        for robot in ("hopper", "walker2d") for label, prefix in (("Return", ""), ("Finished (%)", "finished_"))], names=2)


def exact_age() -> list[str]:
    source = load("age_hit_rate.csv", SOURCE)
    shares = [[100 * float(row[f"{rule}_{part}"]) for rule in ("posterior_mode", "in_order") for part in ("hit", "under", "over")] for row in source]
    names = [*(PATTERNS[row["scenario"]] for row in source), PATTERNS["average"]]
    average = [sum(column) / len(column) for column in zip(*shares, strict=True)]
    rows = [[name, *(number(share, 1) for share in values)] for name, values in zip(names, [*shares, average], strict=True)]
    return table(["Delay pattern", "Most likely age: exact (%)", "too new (%)", "too old (%)", "Oldest age: exact (%)", "too new (%)", "too old (%)"], rows)


def memory() -> list[str]:
    rows = load("forgetting_sweep.csv", SOURCE)
    lengths = sorted({int(row["tau"]) for row in rows})
    names = {"iid_in_support": "Jitter", "ood_changepoint": "Large jump, first 60 steps after the jump"}
    return table(["Delay pattern", *(f"\N{GREEK SMALL LETTER TAU} = {length}" for length in lengths)], [
        [label, *(number(100 * float(one(rows, scenario=name, tau=str(length))["posterior_mode_hit"])) for length in lengths)]
        for name, label in names.items()])


def missing_acknowledgements() -> list[str]:
    rows = [row for row in load("T6/paired_hopper.csv") if row["contrast"] == "censoring" and row["endpoint"] == "raw_return"]
    return table(["Delay pattern", "Gain in return"], [[PATTERNS[row["scenario"]], estimate(row, "delta", sign=True)]
                                                      for name in PATTERNS for row in rows if row["scenario"] == name])


def selection_grid() -> list[str]:
    grid = json.loads((RESULTS / "E2" / "selection.json").read_text(encoding="utf-8"))["ranked_grid"]
    return table(["Rank", "\N{GREEK SMALL LETTER TAU}", "\N{GREEK SMALL LETTER ALPHA}", "Mean gain, four patterns", "Worst single pattern", "Kept"], [
        [str(item["rank"]), str(item["tau"]), f"{item['alpha']:.2f}", number(item["mean_paired_return_delta"], 1, True),
         number(item["worst_scene_delta"]["mean_paired_return_delta"], 1, True), "yes" if item["feasible"] else "no"] for item in grid])


def lean() -> list[str]:
    return table(["Memory", "\N{GREEK SMALL LETTER ALPHA}", "Exact age (%)", "Too new (%)", "Too old (%)", "Return"], [
        [f"\N{GREEK SMALL LETTER TAU} = {row['memory_tau']}", f"{float(row['alpha']):g}",
         *(number(row[f"{share}_percent"], 1) for share in ("exact", "too_new", "too_old")), number(row["mean"])]
        for row in load("lean_sweep.csv", SOURCE)])


def stackcube_measures() -> list[str]:
    rows = load("StackCube_v2/main/absolute.csv")
    names = {"success_at_end_rate": "Stacked at the end (% of runs)", "success_once_rate": "Stacked at least once (% of runs)"}
    return table(["Measure", "Delay pattern", *(RULES[rule] for rule in CODE)], [
        [label, PATTERNS[name], *(number(one(rows, scenario=name, method=method, endpoint=endpoint)["mean"], 1) for method in CODE.values())]
        for endpoint, label in names.items() for name in ("markov_switching", "ood_changepoint", "ood_drifting")], names=2)


def traces() -> list[str]:
    delays, ages = load("E5/trace_distribution.csv"), load("network_ages.csv", SOURCE)
    rows = []
    for scale, label in (("native", "as recorded"), ("x4", "fourfold")):
        for name, network in NETWORKS.items():
            row, age = one(delays, trace=name, scale=scale), one(ages, delay_pattern=f"{name}_{scale}")
            rows.append([f"{network}, {label}", row["p50_delay_steps"], row["p95_delay_steps"], row["max_delay_steps"],
                         number(row["pct_delay_zero"], 1), number(row["pct_out_of_order_arrivals"], 1),
                         number(100 * float(age["oldest_exact"]), 1), number(100 * float(age["same_choice"]), 1)])
    return table(["Network", "Median delay (steps)", "95th percentile", "Longest", "No delay (%)", "Overtaking (%)",
                  "Oldest age is exact (%)", "Same age as our rule (%)"], rows)


def halfcheetah() -> list[str]:
    rows = load("E4/absolute.csv")
    return table(["Delay pattern", *(RULES[rule] for rule in CODE)], [
        [PATTERNS[name], *(number(one(rows, task="halfcheetah", scenario=name, method=method, endpoint="mean_return")["mean"])
                           for method in CODE.values())] for name in ("clean_delay_0", *FOUR)])


def calibration() -> list[str]:
    costs, pooled = load("E6/calibration/costs.csv"), load("E6/holdout/pooled.csv")
    arm = [row for row in load("StackCube_v2/e6/holdout/pooled.csv") if row["endpoint"] == "mean_success_occupancy"]
    scenes = load("StackCube_v2/e6/calibration/scene_costs.csv")
    chosen = json.loads((RESULTS / "StackCube_v2" / "e6" / "calibration" / "calibration.json").read_text(encoding="utf-8"))["alpha"]
    rows = []
    for robot in ("hopper", "walker2d", "stackcube", "halfcheetah"):
        if robot == "stackcube":
            held_out, averaging, digits = arm, "full_hazard_24", 2
            new, old = (sum(float(row["cost_pp"]) for row in scenes if row["direction"] == side) / 2 for side in ("under", "over"))
            alpha = chosen
        else:
            held_out, averaging, digits = [row for row in pooled if row["task"] == robot and row["scenario"] == "priority_pooled"], "full_hazard_48", 0
            cost = one(costs, task=robot, scenario="equal_weight_mean")
            new, old, alpha = cost["under_cost"], cost["over_cost"], cost["alpha"]
        rows.append([ROBOTS[robot], number(new, digits), number(old, digits), f"{float(alpha):.2f}", *(
            estimate(one(held_out, method="upper_quantile_calibrated", baseline=baseline), digits=digits, sign=True)
            for baseline in ("upper_quantile_090", averaging, "in_order_age"))])
    return table(["Robot", "Cost of one step too new", "Cost of one step too old", "Computed \N{GREEK SMALL LETTER ALPHA}",
                  "Against \N{GREEK SMALL LETTER ALPHA} = 0.90", "Against averaging", "Against the oldest age"], rows)


def pickcube() -> list[str]:
    rows = load("T6/absolute_pickcube.csv")
    cases = (("clean_delay_0", "success_once"), ("markov_switching", "success_once"), ("markov_switching", "success_occupancy"),
             ("ood_changepoint", "success_once"), ("ood_changepoint", "post_change_success_occupancy"))
    names = {"success_once": "Succeeded at least once (%)", "success_occupancy": "Time in success (%)",
             "post_change_success_occupancy": "Time in success after the jump (%)"}
    rules = ("none", "averaging", "oldest", "true")
    return table(["Delay pattern", "Measure", *(RULES[rule] for rule in rules)], [
        [PATTERNS[name], names[endpoint], *(number(one(rows, scenario=name, endpoint=endpoint, method=CODE[rule])["score"], 1) for rule in rules)]
        for name, endpoint in cases], names=2)


def runtime() -> list[str]:
    rules = ("none", "averaging", "oldest", "old_side")
    rows = []
    for robot, path, names in (("walker2d", "E4/timing.csv", ("clean_delay_0", *FOUR)),
                               ("stackcube", "StackCube_v2/main/timing.csv", ("clean_delay_0", "markov_switching", "ood_changepoint", "ood_drifting"))):
        timing = load(path)
        for name in names:
            cells = []
            for rule in rules:
                found = [row for row in timing if row["task"] == robot and row["scenario"] == name and row["method"] == CODE[rule]
                         and row["scope"] == "controller.act"]
                cells.append(f"{number(found[0]['p50_ms'], 1)} / {number(found[0]['p95_ms'], 1)}" if found else "\N{EN DASH}")
            rows.append([ROBOTS[robot], PATTERNS[name], *cells])
    return table(["Robot", "Delay pattern", *(RULES[rule] for rule in rules)], rows, names=2)


CONTENT = {
    "hopper": lambda: by_pattern("hopper"),
    "hopper_finished": lambda: by_pattern("hopper", "finished"),
    "hopper_all_policies": lambda: by_pattern("hopper_all_policies"),
    "walker2d": lambda: by_pattern("walker2d"),
    "walker2d_finished": lambda: by_pattern("walker2d", "finished"),
    "stackcube": lambda: by_pattern("stackcube", digits=1),
    "stackcube_measures": stackcube_measures,
    "networks_recorded": lambda: by_pattern("networks_recorded"),
    "networks_x4": lambda: by_pattern("networks_x4"),
    "networks_recorded_finished": lambda: by_pattern("networks_recorded", "finished"),
    "networks_x4_finished": lambda: by_pattern("networks_x4", "finished"),
    "second_hopper": lambda: by_pattern("second_hopper"),
    "second_walker2d": lambda: by_pattern("second_walker2d"),
    "second_stackcube": lambda: by_pattern("second_stackcube", digits=1),
    "gains": gains, "crude_rule": crude_rule, "constant_delays": constant_delays, "wrong_age": wrong_age, "exact_age": exact_age, "memory": memory,
    "missing_acknowledgements": missing_acknowledgements, "selection_grid": selection_grid, "lean": lean, "traces": traces,
    "halfcheetah": halfcheetah, "calibration": calibration, "pickcube": pickcube, "runtime": runtime,
}


def render(text: str) -> str:
    """The document with every table rebuilt. Each table must appear exactly once."""
    names = re.findall(r"<!-- table: (\w+) -->", text)
    if sorted(names) != sorted(CONTENT):
        raise ValueError(f"tables in the document and in this script differ: {sorted(set(names) ^ set(CONTENT))}")
    return re.sub(r"<!-- table: (\w+) -->\n.*?<!-- end -->",
                  lambda found: "\n".join((f"<!-- table: {found[1]} -->", *CONTENT[found[1]](), "<!-- end -->")), text, flags=re.S)


def main() -> None:
    current = DOCUMENT.read_text(encoding="utf-8")
    updated = render(current)
    if "--check" in sys.argv[1:]:
        sys.exit(0 if updated == current else f"{DOCUMENT.name} is out of date")
    DOCUMENT.write_text(updated, encoding="utf-8", newline="\n")
    print(f"{len(CONTENT)} tables written")


if __name__ == "__main__":
    main()
