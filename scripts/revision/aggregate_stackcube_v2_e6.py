"""Report StackCube's deterministic calibration and the SC-E6-H0 prediction."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from aggregate_e1_offsets import COUNTERS, eligible_rates
from aggregate_e6 import alpha_from_costs, offset_counts, realized_magnitude, summarize
from aggregate_t6 import BOOTSTRAP_SEED, RESAMPLES, interval, means_and_bootstrap, write_csv
from prepare_stackcube_v2_e6 import EVAL_EPISODES, NEW_EPISODES, OFFSETS, ROOT, SCENARIOS, SEEDS, STAGE, TASK
from prepare_t6 import write_config
from run_stackcube_v2_e6 import verify_row, verify_session
from run_t6_batch import sha256


def calibration_tables(plan: dict, outcomes: dict) -> tuple[dict, dict]:
    cells = {(seed, offset, scene) for seed in SEEDS for offset in OFFSETS for scene in SCENARIOS}
    if plan["stage"] != STAGE or plan["new_episodes"] != NEW_EPISODES or set(outcomes) != cells:
        raise ValueError("StackCube E6 calibration does not cover all 240 preregistered episodes")
    descriptors = {
        (item["seed"], item["offset"], scene): item for item in plan["runs"] for scene in item["scenarios"]
    }
    if set(descriptors) != cells or sum(len(item["scenarios"]) for item in plan["runs"]) != len(cells):
        raise ValueError("StackCube E6 calibration plan contains duplicate or missing cells")
    for cell, row in outcomes.items():
        item = descriptors[cell]
        if item["eval_episodes"] != EVAL_EPISODES or item["eval_seed"] != plan["eval_seed"]:
            raise ValueError("StackCube E6 calibration changed the episode schedule")
        verify_row(row, item, cell[-1])

    scene_costs = {}
    tables = {"absolute": [], "paired": [], "offset_diagnostics": [], "scene_costs": []}
    costs = {-1: [], 1: []}
    for scene in SCENARIOS:
        label = {
            "task": TASK, "scenario": scene, "endpoint": "mean_success_occupancy", "unit": "pp",
            "training_seeds": " ".join(map(str, SEEDS)), "episodes_per_seed": EVAL_EPISODES, "privileged": True,
        }
        matrices, means, magnitudes, rates = {}, {}, {}, {}
        for offset in OFFSETS:
            rows = [outcomes[seed, offset, scene] for seed in SEEDS]
            # Count discrete successes exactly before applying the exact half-up alpha rounding.
            scores = [[100 * Fraction(sum(steps), len(steps)) for steps in row["episode_success_steps"]]
                      for row in rows]
            means[offset] = sum(sum(seed_scores) / len(seed_scores) for seed_scores in scores) / len(SEEDS)
            matrices[offset] = np.asarray(scores, dtype=np.float64)
            tables["absolute"].append({**label, "offset": offset, **summarize(matrices[offset])})

            counters = [offset_counts(row, offset) for row in rows]
            pooled = {key: sum(values[key] for values in counters) for key in COUNTERS}
            for seed, values in (*zip(SEEDS, counters, strict=True), ("pooled", pooled)):
                tables["offset_diagnostics"].append(
                    {**label, "offset": offset, "training_seed": seed, **values, **eligible_rates(values)}
                )
            rates[str(offset)] = eligible_rates(pooled)
            if offset:
                try:
                    magnitudes[offset] = realized_magnitude(pooled)
                except ValueError as error:
                    raise ValueError(f"StackCube E6 {scene} offset {offset}: {error}") from error

        for left, right in ((0, -1), (0, 1), (-1, 1)):
            tables["paired"].append({
                **label, "offset_left": left, "offset_right": right, **summarize(matrices[left] - matrices[right]),
            })

        costs_for_scene = {}
        for offset, direction in ((-1, "under"), (1, "over")):
            unnormalized = max(Fraction(0), means[0] - means[offset])
            normalized = unnormalized / magnitudes[offset]
            costs[offset].append(normalized)
            _, draws = means_and_bootstrap(matrices[0] - matrices[offset])
            low, high = interval(np.maximum(0, draws) / float(magnitudes[offset]))
            costs_for_scene[direction] = {
                "raw_cost_pp": float(unnormalized), "cost_pp": float(normalized),
                "realized_offset_magnitude": float(magnitudes[offset]),
                "ci95_low_pp": low, "ci95_high_pp": high,
            }
            tables["scene_costs"].append({**label, "direction": direction, **costs_for_scene[direction]})
        scene_costs[scene] = {
            "occupancy_by_offset_pp": {str(offset): float(means[offset]) for offset in OFFSETS},
            "offset_diagnostics": rates,
            "costs": costs_for_scene,
        }

    under, over = (sum(costs[offset]) / len(SCENARIOS) for offset in (-1, 1))
    alpha = alpha_from_costs(under, over)
    return tables, {
        "alpha": float(alpha), "mean_under_cost_pp": float(under), "mean_over_cost_pp": float(over),
        "cost_ratio": float(under / (under + over)) if under + over else None,
        "zero_cost_fallback": under + over == 0,
        "scenes": scene_costs,
        "SC-E6-H0": {
            "passed": Fraction(2, 5) < alpha <= Fraction(3, 4),
            "lower_exclusive": 0.40, "upper_inclusive": 0.75, "endpoint": "calibrated_alpha_point_estimate",
        },
    }


def render_report(calibration: dict) -> str:
    status = "passed" if calibration["SC-E6-H0"]["passed"] else "did not pass"
    lines = [
        "# StackCube E6 calibration", "",
        f"The 240 verified episodes yield α̂ = {calibration['alpha']:.2f}. "
        f"The preregistered point-estimate prediction 0.40 < α̂ ≤ 0.75 {status}.",
        "",
        "| Delay scenario | Underestimation cost (pp) | Overestimation cost (pp) |",
        "| --- | ---: | ---: |",
    ]
    for scene, values in calibration["scenes"].items():
        costs = values["costs"]
        lines.append(f"| {scene} | {costs['under']['cost_pp']:.3f} | {costs['over']['cost_pp']:.3f} |")
    lines.extend([
        "", "Offsets are privileged, applied at every decision after the first physical packet arrives. "
        "Costs use episode-level success occupancy, equally weighted across seeds and then scenarios. "
        "The calibration divides positive costs by the measured mean absolute offset when clipping occurs.",
        "",
        "The cost intervals are descriptive paired hierarchical bootstrap intervals. "
        "They use the observed offset magnitude as a fixed normalization. "
        "The held-out experiment requires independent review and a hash-pinned calibration value.",
        "",
    ])
    return "\n".join(lines)


def aggregate(plan: dict, outcomes: dict, evidence: dict, output: Path) -> dict:
    tables, estimates = calibration_tables(plan, outcomes)
    calibration = {
        "schema_version": 1, "stage": STAGE, "status": "complete", "new_episodes": NEW_EPISODES,
        "eval_seed": plan["eval_seed"], "training_seeds": list(SEEDS), "scenarios": list(SCENARIOS),
        "endpoint": "mean_success_occupancy", "unit": "pp",
        **{key: evidence[key] for key in (
            "manifest_sha256", "execution_receipt_sha256", "retrain_lock_sha256", "git_commit", "source_tree_sha256",
        )},
        **estimates,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    calibration_hash = write_config(output / "calibration.json", calibration)
    (output / "report.md").write_text(render_report(calibration), encoding="utf-8", newline="\n")
    files = [*(f"{name}.csv" for name in tables), "calibration.json", "report.md"]
    write_config(output / "manifest.json", {
        "schema_version": 1, "stage": STAGE, "status": "complete", "new_episodes": NEW_EPISODES,
        **evidence, "bootstrap": {
            "seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "unit": "training_seed_then_episode_pair",
        }, "files": {name: sha256(output / name) for name in files},
    })
    write_config(output / "review_lock.json", {
        "schema_version": 1, "stage": STAGE, "status": "pending_review", "reviewed_by": None,
        "calibration_sha256": calibration_hash,
        **{key: calibration[key] for key in (
            "manifest_sha256", "execution_receipt_sha256", "retrain_lock_sha256",
            "git_commit", "source_tree_sha256", "alpha",
        )},
    })
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "outputs", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    plan, outcomes, evidence = verify_session(
        args.manifest.resolve(), args.project_root.resolve(), args.reference.resolve(), args.outputs.resolve(),
    )
    aggregate(plan, outcomes, evidence, args.output.resolve())


if __name__ == "__main__":
    main()
