"""Summarize verified E4 evaluations and apply the prespecified decisions."""

from __future__ import annotations

from csv import DictReader
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np

from aggregate_t6 import BOOTSTRAP_SEED, RESAMPLES, interval, means_and_bootstrap, write_csv, write_json


ROOT = Path(__file__).resolve().parents[2]
CLEAN = "clean_delay_0"
CHANGE = "ood_changepoint"
STACK = "stackcube"
HALF = "halfcheetah"
MAIN_TASKS = ("walker2d", STACK)
DIRECT = "direct"
LEGACY = "full_hazard"
ORDER = "in_order_age"
UPPER = "upper_quantile"
ORACLE = "cadr_oracle_age"
CONTRASTS = ((UPPER, ORDER), (UPPER, LEGACY), (UPPER, DIRECT), (ORDER, LEGACY), (ORACLE, ORDER))
RAW = "mean_return"
OCCUPANCY = "mean_success_occupancy"
POST_CHANGE = "mean_post_change_success_occupancy"
DP_FIELDS = {
    OCCUPANCY: "success_occupancies",
    "success_at_end_rate": "successes_at_end",
    "success_once_rate": "successes",
    POST_CHANGE: "post_change_success_occupancies",
}
HOPPER_ARCHIVE = Path("results/revision/E3")
HOPPER_HASHES = {
    "absolute.csv": "59a57326d4c330def0f10c2543bd6ee5a87a26fcbe7d00ac3642879b3909c89a",
    "paired.csv": "340fcb3d855a23b97d23f245419b859e80f45f3587bfb4ccd1cb41d74901000b",
}


def summarize(matrix: np.ndarray) -> dict:
    point, draws = means_and_bootstrap(matrix)
    low95, high95 = interval(draws)
    low975, high975 = np.percentile(draws, (1.25, 98.75))
    return {
        "mean": float(point),
        "ci95_low": low95, "ci95_high": high95,
        "ci97_5_low": float(low975), "ci97_5_high": float(high975),
    }


def verified_endpoints(plan: dict, outcomes: dict, clean_checks: dict) -> dict:
    seeds, tasks = plan["seeds"], plan["tasks"]
    expected_clean = {(task, seed) for task in tasks for seed in seeds}
    if clean_checks.keys() != expected_clean or any(value is not True for value in clean_checks.values()):
        raise ValueError("E4 F3 requires a passing bitwise clean gate for every task and training seed")
    cells = {
        (task, seed, method, scene)
        for task, settings in tasks.items()
        for scene, methods in settings["scenario_methods"].items()
        for method in methods for seed in seeds
    }
    if outcomes.keys() != cells:
        raise ValueError("E4 outcomes differ from the complete reviewed worklist")

    endpoints = {}
    for cell, result in outcomes.items():
        task, seed, method, scene = cell
        settings = tasks[task]
        episode_count = settings["eval_episodes"]
        expected_seeds = [settings["eval_seed"] + 100_003 * index for index in range(episode_count)]
        if result["episode_seeds"] != expected_seeds or result["episodes"] != episode_count:
            raise ValueError(f"invalid paired episode order or coverage for {cell}")
        if scene == CLEAN and method == UPPER:
            direct = outcomes[task, seed, DIRECT, CLEAN]
            equal_floats = (DP_FIELDS[OCCUPANCY], DP_FIELDS["success_at_end_rate"], DP_FIELDS["success_once_rate"])
            fields = ("returns", *equal_floats) if task == STACK else ("returns",)
            equal = result["episode_lengths"] == direct["episode_lengths"] and all(
                np.asarray(result[field], dtype="<f8").tobytes() == np.asarray(direct[field], dtype="<f8").tobytes()
                for field in fields
            )
            if not equal:
                raise ValueError(f"E4 F3 failed on {task} training seed {seed}")

        fields = {RAW: "returns"}
        if task == STACK:
            fields = {name: field for name, field in DP_FIELDS.items() if name != POST_CHANGE or scene == CHANGE}
        for endpoint, field in fields.items():
            source = result.get(field) if endpoint == POST_CHANGE else result[field]
            if source is None and endpoint == POST_CHANGE:
                source = []
            values = np.asarray(source, dtype=np.float64)
            valid_shape = values.ndim == 1 and (
                values.size <= episode_count if endpoint == POST_CHANGE else values.size == episode_count
            )
            binary = endpoint in ("success_once_rate", "success_at_end_rate")
            if (
                not valid_shape or not np.isfinite(values).all()
                or (task == STACK and not np.all((0 <= values) & (values <= 1)))
                or (binary and not np.isin(values, (0, 1)).all())
            ):
                raise ValueError(f"invalid E4 {endpoint} vector for {cell}")
            endpoints[(*cell, endpoint)] = values * 100 if task == STACK else values
    return endpoints


def absolute_row(task: str, scene: str, method: str, endpoint: str, vectors: list, expected: int) -> dict:
    complete = all(len(vector) == expected for vector in vectors)
    observed = [float(vector.mean()) for vector in vectors if len(vector)]
    return {
        "task": task, "scenario": scene, "method": method, "endpoint": endpoint,
        "unit": "pp" if task == STACK else "return",
        "seed_count": len(vectors), "episodes_per_seed": expected, "episodes_observed": sum(map(len, vectors)),
        "coverage": "complete" if complete else "descriptive_incomplete_post_change",
        **(summarize(np.stack(vectors)) if complete else {"mean": float(np.mean(observed)) if observed else None}),
    }


def build_tables(plan: dict, outcomes: dict, clean_checks: dict) -> tuple[dict, dict]:
    endpoints = verified_endpoints(plan, outcomes, clean_checks)
    tables = {"absolute": [], "paired": [], "pooled": [], "timing": []}
    scenario_contrasts = {}
    task_summaries = {}
    for task, settings in plan["tasks"].items():
        seeds, count = plan["seeds"], settings["eval_episodes"]
        unit = "pp" if task == STACK else "return"
        primary = settings["primary_metric"]
        task_deltas = {}
        for scene in settings["scenarios"]:
            methods = settings["scenario_methods"][scene]
            vectors = {
                (method, endpoint): [endpoints[task, seed, method, scene, endpoint] for seed in seeds]
                for method in methods
                for endpoint in ((RAW,) if task != STACK else tuple(
                    name for name in DP_FIELDS if name != POST_CHANGE or scene == CHANGE
                ))
            }
            for (method, endpoint), values in vectors.items():
                tables["absolute"].append(absolute_row(task, scene, method, endpoint, values, count))
            for method, baseline in CONTRASTS:
                if method not in methods or baseline not in methods:
                    continue
                for endpoint in (name for candidate, name in vectors if candidate == method):
                    left, right = vectors[method, endpoint], vectors[baseline, endpoint]
                    complete = all(len(vector) == count for vector in (*left, *right))
                    row = {
                        "task": task, "scenario": scene, "method": method, "baseline": baseline,
                        "endpoint": endpoint, "unit": unit, "seed_count": len(seeds),
                        "episodes_per_seed": count,
                        "coverage": "complete" if complete else "paired_unavailable_incomplete_post_change",
                        "method_episodes_observed": sum(map(len, left)),
                        "baseline_episodes_observed": sum(map(len, right)),
                    }
                    if complete:
                        differences = np.stack(left) - np.stack(right)
                        row.update(summarize(differences))
                        row.update({f"seed_{seed}_mean": float(vector.mean())
                                    for seed, vector in zip(seeds, differences, strict=True)})
                        if endpoint == primary:
                            task_deltas[scene, method, baseline] = differences
                            scenario_contrasts[task, scene, method, baseline] = row
                    tables["paired"].append(row)

        # The same episode seed occurs at each scenario within a training seed.
        # Pool paired differences before resampling to keep this blocking intact.
        priority = settings["decision_scenarios"]
        pooled = {}
        for baseline in (ORDER, LEGACY):
            matrix = np.mean([task_deltas[scene, UPPER, baseline] for scene in priority], axis=0)
            report = summarize(matrix)
            pooled[baseline] = report
            tables["pooled"].append({
                "task": task, "method": UPPER, "baseline": baseline, "endpoint": primary, "unit": unit,
                "scenarios": "|".join(priority), "scenario_weight": 1 / len(priority), **report,
            })
        clean = np.stack([endpoints[task, seed, DIRECT, CLEAN, primary] for seed in seeds])
        task_summaries[task] = {"clean_mean": float(clean.mean()), "pooled": pooled}
    tables["timing"] = timing_rows(plan, outcomes)
    return tables, {"scenario_contrasts": scenario_contrasts, "task_summaries": task_summaries}


def timing_rows(plan: dict, outcomes: dict) -> list[dict]:
    rows = []
    for run in plan["runs"]:
        if not run["measure_controller_timing"]:
            continue
        task, seed, method = (run[key] for key in ("task", "seed", "method_id"))
        for scene in run["scenarios"]:
            result = outcomes[task, seed, method, scene]
            timing = result["controller_timing"]
            low, high = result["inference_ms_p50"], result["inference_ms_p95"]
            if (
                timing["scope"] != "controller.act" or timing["cuda_synchronized"] is not True
                or timing["samples"] != sum(result["episode_lengths"])
                or not np.isfinite([low, high]).all() or not 0 <= low <= high
            ):
                raise ValueError(f"invalid E4 timing result for {task}, {seed}, {method}, {scene}")
            rows.append({
                "task": task, "training_seed": seed, "method": method, "scenario": scene,
                "scope": timing["scope"], "samples": timing["samples"], "cuda_synchronized": True,
                "p50_ms": low, "p95_ms": high,
            })
    return rows


def positive_scenes(task: str, priority: list[str], contrasts: dict, baseline: str, low: str) -> list[str]:
    return [scene for scene in priority if contrasts[task, scene, UPPER, baseline][low] > 0]


def holm_ruger(tasks: dict, contrasts: dict, safety_gate: bool) -> dict:
    first, second = {}, {}
    for task in MAIN_TASKS:
        priority = tasks[task]["decision_scenarios"]
        first[task] = positive_scenes(task, priority, contrasts, ORDER, "ci97_5_low")
        second[task] = positive_scenes(task, priority, contrasts, ORDER, "ci95_low")
    strict = [task for task in MAIN_TASKS if len(first[task]) >= 2]
    step_one = bool(strict) and safety_gate
    result = {"passed": step_one, "family_level": 0.05, "safety_gate_passed": safety_gate, "tasks": {}}
    for task in MAIN_TASKS:
        step_two = step_one and task not in strict
        confirmed = step_one and (task in strict or (step_two and len(second[task]) >= 2))
        result["tasks"][task] = {
            "confirmed": confirmed, "step_1_passed": safety_gate and task in strict,
            "step_1_positive_scenarios": first[task], "step_2_tested": step_two,
            "step_2_positive_scenarios": second[task] if step_two else None,
            "step_2_passed": step_two and len(second[task]) >= 2,
        }
    return result


def hopper_reference(project_root: Path, priority: list[str]) -> dict:
    archive = {}
    for filename, digest in HOPPER_HASHES.items():
        content = (project_root / HOPPER_ARCHIVE / filename).read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError("published E3 Hopper reference digest mismatch")
        archive[filename] = list(DictReader(StringIO(content.decode("utf-8"))))
    differences = {
        row["scenario"]: float(row["mean"]) for row in archive["paired.csv"]
        if row["hypothesis"] == "H1" and row["scenario"] in priority
        and row["training_seeds"] == "103|104|105" and row["method"] == UPPER and row["baseline_method"] == ORDER
    }
    clean, = (
        float(row["mean"]) for row in archive["absolute.csv"]
        if row["scenario"] == CLEAN and row["method"] == DIRECT and row["training_seeds"] == "103|104|105"
    )
    if differences.keys() != set(priority) or clean <= 0:
        raise ValueError("published E3 Hopper reference differs from the E4 prediction")
    raw = float(np.mean(list(differences.values())))
    return {"raw_gain": raw, "clean_return": clean, "relative_gain_pct": 100 * raw / clean}


def assess_decision(plan: dict, statistics: dict, hopper: dict, *, stackcube_unavailable=False) -> dict:
    tasks, contrasts = plan["tasks"], statistics["scenario_contrasts"]
    summaries = statistics["task_summaries"]
    failure = {}
    for task, settings in tasks.items():
        clean_mean = summaries[task]["clean_mean"]
        margin = 3.0 if task == STACK else max(100.0, 0.03 * clean_mean)
        tested = [scene for scene in settings["scenarios"] if (task, scene, UPPER, ORDER) in contrasts]
        missing = [scene for scene in settings["scenarios"] if scene not in tested]
        if missing != ([CLEAN] if task == STACK else []):
            raise ValueError(f"incomplete E4 harm contrast for {task}")
        harm = [scene for scene in tested if contrasts[task, scene, UPPER, ORDER]["ci95_high"] < -margin]
        pooled = summaries[task]["pooled"][LEGACY]
        f2 = pooled["ci95_high"] < 0
        failure[task] = {
            "F1": bool(harm), "F2": f2, "F3": False, "transfer_failure": bool(harm) or f2,
            "harm_margin": margin, "scenarios_tested_for_F1": tested, "harm_scenarios": harm,
            "unmeasured_in_order_scenarios": missing, "clean_direct_bitwise_equal": True,
            "legacy_priority_pooled_difference": pooled,
        }

    if stackcube_unavailable:
        h1 = incomplete_h1(tasks, contrasts, failure)
    else:
        # StackCube's clean gate compares direct and upper quantile bitwise.
        safety = not any(failure[task]["F1"] for task in MAIN_TASKS)
        h1 = holm_ruger(tasks, contrasts, safety)
    h2 = {}
    for task, required in zip(MAIN_TASKS, (3, 2), strict=True):
        if task not in tasks:
            h2[task] = {"passed": None, "positive_scenarios": None, "required": required, "assessment": "not_run"}
            continue
        scenes = positive_scenes(task, tasks[task]["decision_scenarios"], contrasts, LEGACY, "ci95_low")
        h2[task] = {"passed": len(scenes) >= required, "positive_scenarios": scenes, "required": required}
    half_priority = tasks[HALF]["decision_scenarios"]
    half_positive = positive_scenes(HALF, half_priority, contrasts, DIRECT, "ci95_low")
    normalized = {"hopper": hopper}
    for task in ("walker2d", HALF):
        clean = summaries[task]["clean_mean"]
        raw = summaries[task]["pooled"][ORDER]["mean"]
        normalized[task] = {
            "raw_gain": raw, "clean_return": clean,
            "relative_gain_pct": 100 * raw / clean if clean > 0 else None,
        }
    raw_gains = [normalized[task]["raw_gain"] for task in (HALF, "hopper", "walker2d")]
    ratios = [normalized[task]["relative_gain_pct"] for task in (HALF, "hopper", "walker2d")]
    prediction = None if any(value is None for value in ratios) else ratios[0] < min(ratios[1:])
    half_vs_order = positive_scenes(HALF, half_priority, contrasts, ORDER, "ci95_low")
    h3 = {
        "safety_and_direct_superiority_passed": not failure[HALF]["F1"] and len(half_positive) >= 3,
        "positive_vs_direct_scenarios": half_positive,
        "descriptive_positive_vs_in_order_scenarios": half_vs_order,
        "normalized_prediction_supported": prediction,
        "raw_direction_agrees": raw_gains[0] < min(raw_gains[1:]),
        "task_gains": normalized, "hopper_reference_file_sha256": HOPPER_HASHES,
    }
    transfers = {
        task: "transfer_failed" if failure[task]["transfer_failure"] else (
            "positive_transfer" if h1["tasks"][task]["confirmed"] else "safe_parity"
        )
        for task in MAIN_TASKS if task in tasks
    }
    if stackcube_unavailable:
        transfers[STACK] = "not_run"
    walker, stack = (transfers[task] for task in MAIN_TASKS)
    if stackcube_unavailable:
        writeup = "C_incomplete_no_stackcube"
    elif (
        walker == "safe_parity" and stack == "positive_transfer"
        and h1["tasks"][STACK]["step_1_passed"] and failure[HALF]["F2"]
    ):
        writeup = "D"
    elif walker == "safe_parity" and stack in ("safe_parity", "transfer_failed"):
        writeup = "C_complete"
    elif walker == "transfer_failed" or not h1["passed"]:
        writeup = "C"
    elif walker == "positive_transfer" and failure[HALF]["transfer_failure"]:
        writeup = "B"
    elif walker == "positive_transfer" and stack != "transfer_failed" and (prediction is True or not half_vs_order):
        writeup = "A"
    else:
        writeup = "unmapped"
    return {
        "H1": h1, "H2": h2, "H3": h3, "failure_conditions": failure,
        "transfer_classification": transfers, "writeup_case": writeup,
    }


def incomplete_h1(tasks: dict, contrasts: dict, failure: dict) -> dict:
    walker = "walker2d"
    priority = tasks[walker]["decision_scenarios"]
    strict = positive_scenes(walker, priority, contrasts, ORDER, "ci97_5_low")
    nominal = positive_scenes(walker, priority, contrasts, ORDER, "ci95_low")
    if failure[walker]["transfer_failure"] or len(strict) >= 2 or len(nominal) >= 2:
        raise ValueError("the preregistered missing-StackCube case requires Walker2d safe parity")
    return {
        "passed": False, "family_level": 0.05, "safety_gate_passed": None,
        "assessment": "incomplete_not_confirmed",
        "tasks": {
            walker: {"confirmed": False, "step_1_passed": False, "step_1_positive_scenarios": strict,
                     "step_2_tested": False, "step_2_positive_scenarios": None, "step_2_passed": False,
                     "descriptive_positive_scenarios_at_95": nominal, "priority_scenario_count": len(priority)},
            STACK: {"confirmed": None, "assessment": "not_run"},
        },
    }


def report_text(decision: dict) -> str:
    h1, h2, h3 = (decision[key] for key in ("H1", "H2", "H3"))
    incomplete = decision["writeup_case"] == "C_incomplete_no_stackcube"
    lines = [
        "# E4 cross-task transfer", "",
        "The locked upper-quantile policy used τ = 12 and α = 0.90 throughout.",
        f"Intervals use {RESAMPLES:,} paired seed-first bootstrap draws with seed {BOOTSTRAP_SEED}.",
        "Walker2d and HalfCheetah contrasts use raw return.",
        *([] if incomplete else [
            "StackCube contrasts use percentage points. Its clean gate checks bitwise equality with direct execution.",
            "The in-order baseline was unmeasured at zero delay for StackCube.",
            "A missing post-change array prevents a complete paired interval for that secondary endpoint.",
        ]), "",
        f"The prespecified write-up case is `{decision['writeup_case']}`.", "",
        "| Task | H1 confirmed | H2 passed | F1 triggered | F2 triggered |",
        "| --- | --- | --- | --- | --- |",
    ]
    for task in (*MAIN_TASKS, HALF):
        if task not in decision["failure_conditions"]:
            lines.append("| StackCube | Not run | Not run | NA | NA |")
            continue
        failure = decision["failure_conditions"][task]
        primary = h1["tasks"].get(task, {}).get("confirmed", "NA")
        secondary = h2.get(task, {}).get("passed", "NA")
        lines.append(f"| {task} | {primary} | {secondary} | {failure['F1']} | {failure['F2']} |")
    if incomplete:
        walker = h1["tasks"]["walker2d"]
        count = walker["priority_scenario_count"]
        tested = len(decision["failure_conditions"]["walker2d"]["scenarios_tested_for_F1"])
        lines.extend([
            "", "The preregistered joint Walker2d and StackCube hypothesis E4-H1 was not confirmed.",
            f"Walker2d showed safe parity across the {tested} assessed scenarios. It reached "
            f"{len(walker['step_1_positive_scenarios'])}/{count} priority scenarios at 97.5% and "
            f"{len(walker['descriptive_positive_scenarios_at_95'])}/{count} at 95%. Both counts were below the threshold of two.",
            "StackCube was omitted because the original HDF5 could not be recovered and the regenerated data "
            "did not pass verification. The original protocol was therefore incomplete.",
        ])
    elif decision["writeup_case"] in ("C_complete", "D"):
        lines.append("")
        lines.append("Walker2d was classified as safe parity under the preregistered criteria.")
        if decision["writeup_case"] == "D":
            lines.append("StackCube drove the joint E4-H1 result through the first Holm–Rüger step. HalfCheetah triggered F2.")
    lines.extend([
        "", f"HalfCheetah passed the H3 safety and direct-superiority checks — {h3['safety_and_direct_superiority_passed']}.",
        f"The normalized directional prediction was supported — {h3['normalized_prediction_supported']}.", "",
        "The pooled contrasts use equal weights across the prespecified priority scenarios.",
        "The safe-parity label indicates the task did not confirm superiority or trigger a transfer failure.",
        "The timing table is descriptive and includes synchronized `controller.act` measurements.", "",
    ])
    return "\n".join(lines)


def aggregate(plan: dict, outcomes: dict, clean_checks: dict, evidence: dict, output: Path,
              *, project_root: Path | None = None, stackcube_unavailable=False) -> dict:
    planned_episodes = plan["new_episodes"]
    if stackcube_unavailable:
        plan = {
            **plan,
            "tasks": {task: settings for task, settings in plan["tasks"].items() if task != STACK},
            "runs": [item for item in plan["runs"] if item["task"] != STACK],
        }
    tables, statistics = build_tables(plan, outcomes, clean_checks)
    hopper = hopper_reference(project_root or ROOT, plan["tasks"][HALF]["decision_scenarios"])
    decision = assess_decision(plan, statistics, hopper, stackcube_unavailable=stackcube_unavailable)
    output.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        write_csv(output / f"{key}.csv", rows)
    write_json(output / "decision.json", decision)
    (output / "report.md").write_text(report_text(decision), encoding="utf-8")
    files = [*(f"{name}.csv" for name in tables), "decision.json", "report.md"]
    manifest = {
        "schema_version": 1, "stage": "e4",
        "status": "incomplete_no_stackcube" if stackcube_unavailable else "complete",
        "selection": plan["selection"], "evidence": evidence,
        "new_episodes": sum(row["episodes"] for row in outcomes.values()), "decision": decision,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "interval_levels": [0.95, 0.975]},
        "files": {name: sha256((output / name).read_bytes()).hexdigest() for name in files},
    }
    if stackcube_unavailable:
        manifest["planned_episodes"] = planned_episodes
    write_json(output / "manifest.json", manifest)
    return manifest
