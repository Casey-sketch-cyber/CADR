"""Analyze verified E6 calibration or holdout evaluations."""

from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import floor, isfinite, isclose
from pathlib import Path

import numpy as np

from aggregate_e1_offsets import COUNTERS, eligible_rates
from aggregate_t6 import BOOTSTRAP_SEED, RESAMPLES, interval, means_and_bootstrap, write_csv, write_json


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("hopper", "walker2d", "halfcheetah")
CLEAN = "clean_delay_0"
DIRECT = "direct"
ORDER = "in_order_age"
LEGACY = "full_hazard_48"
MATCHED_HAZARD = "full_hazard_12"
FIXED = "upper_quantile_090"
CALIBRATED = "upper_quantile_calibrated"
METHODS = (CALIBRATED, FIXED, MATCHED_HAZARD, LEGACY, ORDER, DIRECT)
OFFSETS = {-1: "offset_neg1", 0: "offset_zero", 1: "offset_pos1"}
SOURCE_FIELDS = ("manifest_sha256", "execution_receipt_sha256", "git_commit", "source_tree_sha256")


def summarize(matrix: np.ndarray) -> dict:
    mean, draws = means_and_bootstrap(matrix)
    low, high = interval(draws)
    return {"mean": float(mean), "ci95_low": low, "ci95_high": high}


def validate_outcomes(plan: dict, outcomes: dict) -> dict:
    runs = plan["runs"]
    cells = {
        (run["task"], run["seed"], run["method_id"], scene): run
        for run in runs for scene in run["scenarios"]
    }
    if (
        set(outcomes) != set(cells)
        or len(cells) != sum(len(run["scenarios"]) for run in runs)
        or sum(run["eval_episodes"] for run in cells.values()) != plan["new_episodes"]
    ):
        raise ValueError("E6 outcomes differ from the reviewed worklist")

    arrays = {}
    for cell, run in cells.items():
        task, _, method, scene = cell
        row = outcomes[cell]
        count = plan["tasks"][task]["eval_episodes"]
        eval_seed = plan["tasks"][task]["eval_seed"]
        expected = [eval_seed + 100_003 * index for index in range(count)]
        episode_seeds = row["episode_seeds"]
        lengths = row["episode_lengths"]
        returns = row["returns"]
        if (
            run["eval_seed"] != eval_seed or run["eval_episodes"] != count
            or row["scenario"] != scene or row["method"] != run["evaluator_method"]
            or row["privileged_selected_age"] is not (plan["phase"] == "calibration")
            or row["episodes"] != count or episode_seeds != expected
            or any(type(seed) is not int for seed in episode_seeds)
            or len(lengths) != count or any(type(length) is not int or length < 1 for length in lengths)
            or len(returns) != count or any(type(value) not in (int, float) or not isfinite(value) for value in returns)
        ):
            raise ValueError(f"invalid E6 episode identity or results for {task}/{method}/{scene}")
        arrays[cell] = np.asarray(returns, dtype="<f8")
    return arrays


def offset_counts(row: dict, offset: int) -> dict:
    diagnostics = row["age_offset_diagnostics"]
    counters = {name: diagnostics[name] for name in COUNTERS}
    steps, eligible, gated, effective_sum, clipped = counters.values()
    if (
        any(type(value) is not int for value in counters.values())
        or steps != sum(row["episode_lengths"]) or eligible < 0 or gated < 0 or eligible + gated != steps
        or not 0 <= clipped <= eligible or (offset == 0 and clipped != 0)
        or effective_sum != offset * (eligible - clipped)
    ):
        raise ValueError(f"invalid E6 offset counts for {row['scenario']}, offset {offset}")
    for name, expected in eligible_rates(counters).items():
        actual = diagnostics[name]
        matches = actual is None if expected is None else (
            type(actual) in (int, float) and isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
        )
        if not matches:
            raise ValueError(f"invalid E6 {name} for {row['scenario']}, offset {offset}")
    return counters


def realized_magnitude(counters: dict) -> Fraction:
    eligible = counters["offset_eligible_steps"]
    offset_sum = counters["effective_offset_sum"]
    if eligible == 0 or offset_sum == 0:
        raise ValueError("E6 cost normalization is undefined when a requested ±1 offset was never applied")
    return Fraction(abs(offset_sum), eligible)


def exact_mean(matrix: np.ndarray) -> Fraction:
    return sum(Fraction(float(value)) for value in matrix.flat) / matrix.size


def alpha_from_costs(under: Fraction, over: Fraction) -> Fraction:
    if under + over == 0:
        return Fraction(1, 2)
    ratio = under / (under + over)
    clipped = min(Fraction(19, 20), max(Fraction(1, 10), ratio))
    return Fraction(floor(20 * clipped + Fraction(1, 2)), 20)


def table_cell(task: str, scene: str, plan: dict) -> dict:
    return {
        "task": task, "scenario": scene, "endpoint": "mean_return", "unit": "return",
        "seed_count": len(plan["seeds"]), "training_seeds": "|".join(map(str, plan["seeds"])),
        "episodes_per_seed": plan["tasks"][task]["eval_episodes"],
    }


def paired_cell(common: dict, method: str, baseline: str, matrix: np.ndarray, seeds: list[int],
                *, same_execution: bool = False) -> dict:
    return {
        **common, "method": method, "baseline": baseline, "same_execution": same_execution,
        **summarize(matrix), **{f"seed_{seed}_mean": float(row.mean()) for seed, row in zip(seeds, matrix, strict=True)},
    }


def calibrate(plan: dict, outcomes: dict, arrays: dict) -> tuple[dict, dict]:
    seeds = plan["seeds"]
    tables = {"absolute": [], "paired": [], "offset_diagnostics": []}
    per_task = {}
    for task in TASKS:
        scene_costs, under, over = {}, [], []
        for scene in plan["tasks"][task]["scenarios"]:
            common = {**table_cell(task, scene, plan), "privileged": True}
            scores, magnitudes, diagnostics = {}, {}, {}
            for offset, method in OFFSETS.items():
                keys = [(task, seed, method, scene) for seed in seeds]
                matrix = np.stack([arrays[key] for key in keys])
                scores[offset] = matrix
                tables["absolute"].append({**common, "offset": offset, **summarize(matrix)})
                counts = [offset_counts(outcomes[key], offset) for key in keys]
                pooled = {name: sum(count[name] for count in counts) for name in COUNTERS}
                for seed, count in [*zip(seeds, counts, strict=True), ("pooled", pooled)]:
                    tables["offset_diagnostics"].append({
                        **common, "offset": offset, "training_seed": seed, **count, **eligible_rates(count),
                    })
                diagnostics[str(offset)] = eligible_rates(pooled)
                if offset != 0:
                    try:
                        magnitudes[offset] = realized_magnitude(pooled)
                    except ValueError as error:
                        raise ValueError(f"{task}/{scene} offset {offset}: {error}") from error

            averages = {offset: exact_mean(matrix) for offset, matrix in scores.items()}
            under_raw, over_raw = (max(Fraction(0), averages[0] - averages[offset]) for offset in (-1, 1))
            under.append(under_raw / magnitudes[-1])
            over.append(over_raw / magnitudes[1])
            scene_costs[scene] = {
                "returns_by_offset": {str(key): float(value) for key, value in averages.items()},
                "under_cost_before_normalization": float(under_raw),
                "over_cost_before_normalization": float(over_raw),
                "under_cost": float(under[-1]), "over_cost": float(over[-1]),
                "offset_diagnostics": diagnostics,
            }
            for left, right in ((0, -1), (0, 1), (-1, 1)):
                tables["paired"].append(paired_cell(
                    common, OFFSETS[left], OFFSETS[right], scores[left] - scores[right], seeds,
                ))

        under_mean, over_mean = sum(under) / len(under), sum(over) / len(over)
        total_cost = under_mean + over_mean
        alpha = alpha_from_costs(under_mean, over_mean)
        per_task[task] = {
            "scenarios": scene_costs, "mean_under_cost": float(under_mean), "mean_over_cost": float(over_mean),
            "cost_ratio": float(under_mean / total_cost) if total_cost else None,
            "zero_cost_fallback": total_cost == 0, "alpha": float(alpha),
        }

    alphas = {task: values["alpha"] for task, values in per_task.items()}
    return tables, {
        "alpha_by_task": alphas, "tasks": per_task,
        "H0": {"passed": alphas["halfcheetah"] < min(alphas["walker2d"], alphas["hopper"]),
               "endpoint": "calibrated_alpha_point_estimate"},
    }


def clean_pairs(task: str, method: str, seeds: list[int], outcomes: dict, arrays: dict) -> None:
    for seed in seeds:
        left, right = (task, seed, method, CLEAN), (task, seed, DIRECT, CLEAN)
        if (
            outcomes[left]["episode_lengths"] != outcomes[right]["episode_lengths"]
            or arrays[left].tobytes() != arrays[right].tobytes()
        ):
            raise ValueError(f"E6 clean bitwise gate failed for {task} seed {seed}")


def holdout(plan: dict, outcomes: dict, arrays: dict) -> tuple[dict, dict]:
    seeds = plan["seeds"]
    aliases, alphas = plan["upper_quantile_aliases"], plan["alpha_by_task"]
    if aliases != {task: FIXED for task in TASKS if alphas[task] == 0.90}:
        raise ValueError("E6 identical-configuration aliases disagree with the locked alpha values")
    tables = {"absolute": [], "paired": [], "pooled": []}
    per_task = {}
    for task in TASKS:
        active = aliases.get(task, CALIBRATED)
        clean_pairs(task, active, seeds, outcomes, arrays)
        settings = plan["tasks"][task]
        matrices = {}
        scenario_contrasts = {}
        for scene, executed in settings["scenario_methods"].items():
            common = table_cell(task, scene, plan)
            methods = {method: active if method == CALIBRATED else method for method in METHODS}
            methods = {method: actual for method, actual in methods.items() if actual in executed}
            for method, actual in methods.items():
                matrix = np.stack([arrays[task, seed, actual, scene] for seed in seeds])
                matrices[scene, method] = matrix
                tables["absolute"].append({
                    **common, "method": method, "executed_method": actual, **summarize(matrix),
                })
            for method, baseline in combinations(methods, 2):
                row = paired_cell(
                    common, method, baseline, matrices[scene, method] - matrices[scene, baseline], seeds,
                    same_execution=methods[method] == methods[baseline],
                )
                tables["paired"].append(row)
                scenario_contrasts[scene, method, baseline] = row

        priority = settings["decision_scenarios"]
        common = {**table_cell(task, "priority_pooled", plan), "scenarios": "|".join(priority),
                  "scenario_weight": 1 / len(priority)}
        pooled = {}
        for method, baseline in combinations((method for method in METHODS if method != DIRECT), 2):
            # Pool within the same seed and episode index before resampling.
            matrix = np.mean([matrices[scene, method] - matrices[scene, baseline] for scene in priority], axis=0)
            row = paired_cell(common, method, baseline, matrix, seeds,
                              same_execution=task in aliases and (method, baseline) == (CALIBRATED, FIXED))
            tables["pooled"].append(row)
            if method == CALIBRATED:
                pooled[baseline] = {key: row[key] for key in ("mean", "ci95_low", "ci95_high", "same_execution")}

        clean_mean = float(matrices[CLEAN, DIRECT].mean())
        margin = max(100.0, 0.03 * clean_mean)
        harm_scenarios = [
            scene for scene in settings["scenarios"]
            if scenario_contrasts[scene, CALIBRATED, ORDER]["ci95_high"] < -margin
        ]
        per_task[task] = {
            "calibrated_alpha": alphas[task], "identical_to_fixed_alpha": task in aliases,
            "clean_return": clean_mean, "clean_bitwise_gate_passed": True, "harm_margin": margin,
            "harm_scenarios": harm_scenarios, "pooled_calibrated_contrasts": pooled,
        }

    half, walker, hopper = (per_task[task] for task in ("halfcheetah", "walker2d", "hopper"))
    half_improves = half["pooled_calibrated_contrasts"][FIXED]["ci95_low"] > 0
    half_legacy_upper = half["pooled_calibrated_contrasts"][LEGACY]["ci95_high"] >= 0
    walker_improves = walker["pooled_calibrated_contrasts"][LEGACY]["ci95_low"] > 0
    walker_no_harm = not walker["harm_scenarios"]
    hopper_within_margin = hopper["pooled_calibrated_contrasts"][FIXED]["ci95_low"] >= -hopper["harm_margin"]
    hopper_no_harm = not hopper["harm_scenarios"]
    return tables, {
        "alpha_by_task": {task: alphas[task] for task in TASKS}, "upper_quantile_aliases": aliases,
        "tasks": per_task,
        "H1": {"passed": half_improves and half_legacy_upper, "improves_over_fixed_alpha": half_improves,
               "legacy_upper_bound_nonnegative": half_legacy_upper},
        "H2": {"passed": walker_improves and walker_no_harm, "improves_over_legacy": walker_improves,
               "no_scenario_harm_triggered": walker_no_harm},
        "H2b": {"passed": hopper_within_margin and hopper_no_harm, "within_margin_of_fixed_alpha": hopper_within_margin,
                "no_scenario_harm_triggered": hopper_no_harm},
    }


def report_text(decision: dict, episodes: int) -> str:
    calibration = decision["phase"] == "calibration"
    lines = [
        f"# E6 {'cost-ratio calibration' if calibration else 'holdout evaluation'}", "",
        f"The verified worklist contains {episodes:,} executed episodes across Hopper, Walker2d, and HalfCheetah.",
        "E6 was designed after E4. Calibration and holdout use disjoint training seeds, and the holdout uses new "
        "evaluation seeds.",
        f"Intervals use {RESAMPLES:,} paired hierarchical bootstrap draws with seed {BOOTSTRAP_SEED}.", "",
        "| Task | Calibrated alpha |", "| --- | ---: |",
    ]
    lines.extend(f"| {task} | {value:.2f} |" for task, value in decision["alpha_by_task"].items())
    if calibration:
        lines.extend(["", f"H0 point-estimate direction supported — {decision['H0']['passed']}.",
                      "The offset diagnostics pool counts over eligible decisions. The formula uses the two scenes "
                      "with equal weights. The selected values are submitted for review before holdout."])
    else:
        lines.append("")
        lines.extend(f"{hypothesis} passed — {decision[hypothesis]['passed']}." for hypothesis in ("H1", "H2", "H2b"))
        lines.extend(["", "The four priority scenarios are weighted equally within each seed and episode pair. "
                      "Direct was evaluated only at zero delay."])
        for task in decision["upper_quantile_aliases"]:
            lines.append(f"The formula selected 0.90 for {task}. Both labels use one execution.")
    return "\n".join([*lines, ""])


def aggregate(plan: dict, outcomes: dict, evidence: dict, output: Path) -> dict:
    if plan["stage"] != "e6" or plan["phase"] not in ("calibration", "holdout"):
        raise ValueError("invalid E6 stage or phase")
    calibration = plan["phase"] == "calibration"
    arrays = validate_outcomes(plan, outcomes)
    tables, fields = (calibrate if calibration else holdout)(plan, outcomes, arrays)
    decision = {
        "schema_version": 1, "stage": "e6", "phase": plan["phase"], "status": "complete",
        "new_episodes": plan["new_episodes"],
        **{name: evidence[name] for name in SOURCE_FIELDS}, **fields,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    decision_file = "calibration.json" if calibration else "decision.json"
    write_json(output / decision_file, decision)
    (output / "report.md").write_text(report_text(decision, plan["new_episodes"]), encoding="utf-8")
    files = [*(f"{name}.csv" for name in tables), decision_file, "report.md"]
    manifest = {
        "schema_version": 1, "stage": "e6", "phase": plan["phase"], "status": "complete",
        "new_episodes": plan["new_episodes"], "evidence": evidence, "decision_file": decision_file,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "interval_level": 0.95},
        "files": {name: sha256((output / name).read_bytes()).hexdigest() for name in files},
    }
    if not calibration:
        manifest["calibration_lock"] = plan["calibration_lock"]
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    from run_e6 import verify_session

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-lock", type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    plan, outcomes, evidence = verify_session(args.manifest, args.project_root, args.reference, args.outputs,
                                               calibration_lock=args.calibration_lock)
    aggregate(plan, outcomes, evidence, args.output)


if __name__ == "__main__":
    main()
