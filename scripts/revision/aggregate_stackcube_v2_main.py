"""Publish aggregate tables and prespecified decisions for StackCube v2 main."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from aggregate_e4 import (
    CHANGE, CLEAN, DIRECT, DP_FIELDS, LEGACY, OCCUPANCY, ORACLE, ORDER, POST_CHANGE, UPPER,
    absolute_row, timing_rows, verified_endpoints,
)
from aggregate_t6 import BOOTSTRAP_SEED, RESAMPLES, interval, means_and_bootstrap, write_csv, write_json
from prepare_stackcube_v2_main import ROOT, STAGE, TASK
from run_stackcube_v2_main import ABORT, verify_session


PAIR_ORDER = (ORACLE, UPPER, ORDER, LEGACY, DIRECT)
MARGIN = 3.0


def summarize(matrix: np.ndarray) -> dict:
    mean, draws = means_and_bootstrap(matrix)
    low, high = interval(draws)
    return {"mean": float(mean), "ci95_low": low, "ci95_high": high}


def build_tables(plan: dict, outcomes: dict, evidence: dict) -> tuple[dict, dict, dict]:
    clean = {(TASK, int(seed)): all(flags.values()) for seed, flags in evidence["clean_checks"].items()}
    endpoints = verified_endpoints(plan, outcomes, clean)
    seeds = plan["seeds"]
    settings = plan["tasks"][TASK]
    count = settings["eval_episodes"]
    tables = {"absolute": [], "paired": [], "pooled": []}
    primary_deltas, primary_contrasts = {}, {}

    for scene in settings["scenarios"]:
        methods = settings["scenario_methods"][scene]
        for endpoint in DP_FIELDS:
            if endpoint == POST_CHANGE and scene != CHANGE:
                continue
            vectors = {method: [endpoints[TASK, seed, method, scene, endpoint] for seed in seeds] for method in methods}
            for method, values in vectors.items():
                row = absolute_row(TASK, scene, method, endpoint, values, count)
                row.pop("ci97_5_low", None)
                row.pop("ci97_5_high", None)
                tables["absolute"].append(row)
            ordered_methods = (method for method in PAIR_ORDER if method in methods)
            for method, baseline in combinations(ordered_methods, 2):
                left, right = vectors[method], vectors[baseline]
                complete = all(len(vector) == count for vector in (*left, *right))
                row = {
                    "task": TASK, "scenario": scene, "method": method, "baseline": baseline,
                    "endpoint": endpoint, "unit": "pp", "seed_count": len(seeds), "episodes_per_seed": count,
                    "coverage": "complete" if complete else "paired_unavailable_incomplete_post_change",
                    "method_episodes_observed": sum(map(len, left)), "baseline_episodes_observed": sum(map(len, right)),
                }
                if complete:
                    deltas = np.stack(left) - np.stack(right)
                    row.update(summarize(deltas))
                    row.update({f"seed_{seed}_mean": float(values.mean()) for seed, values in zip(seeds, deltas, strict=True)})
                    if endpoint == OCCUPANCY:
                        primary_deltas[scene, method, baseline] = deltas
                        primary_contrasts[scene, method, baseline] = row
                tables["paired"].append(row)

    priority = settings["decision_scenarios"]
    pooled = {}
    for method, baseline in combinations(PAIR_ORDER, 2):
        deltas = np.mean([primary_deltas[scene, method, baseline] for scene in priority], axis=0)
        values = summarize(deltas)
        tables["pooled"].append({
            "task": TASK, "method": method, "baseline": baseline, "endpoint": OCCUPANCY,
            "unit": "pp", "scenarios": "|".join(priority), "scenario_weight": 1 / len(priority),
            "seed_count": len(seeds), "episodes_per_seed": count, **values,
            **{f"seed_{seed}_mean": float(row.mean()) for seed, row in zip(seeds, deltas, strict=True)},
        })
        pooled[method, baseline] = values
    tables["timing"] = timing_rows(plan, outcomes)
    return tables, primary_contrasts, pooled


def assess_decision(settings: dict, contrasts: dict, pooled: dict) -> dict:
    covered = [scene for scene in settings["scenarios"] if (scene, UPPER, ORDER) in contrasts]
    missing = [scene for scene in settings["scenarios"] if scene not in covered]
    if missing != [CLEAN]:
        raise ValueError("Unexpected StackCube v2 SC-F1 contrast coverage")
    harms = [scene for scene in covered if contrasts[scene, UPPER, ORDER]["ci95_high"] < -MARGIN]
    legacy = pooled[UPPER, LEGACY]
    f2 = legacy["ci95_high"] < 0
    priority = settings["decision_scenarios"]
    in_order_positive = [scene for scene in priority if contrasts[scene, UPPER, ORDER]["ci95_low"] > 0]
    legacy_positive = [scene for scene in priority if contrasts[scene, UPPER, LEGACY]["ci95_low"] > 0]
    h1, h2 = len(in_order_positive) >= 2 and not harms, len(legacy_positive) >= 2
    if h1:
        classification = "SC_mixed_f2_triggered" if f2 else "SC_positive_transfer"
    else:
        classification = "SC_transfer_failure" if harms or f2 else "SC_safe_parity"
    return {
        "classification": classification, "primary_endpoint": OCCUPANCY, "unit": "pp",
        "SC-H1": {"passed": h1, "fwer_bound": 0.0375, "positive_scenarios": in_order_positive,
                  "priority_scenarios": priority, "required_positive": 2, "safety_gate_passed": not harms},
        "SC-H2": {"passed": h2, "nominal_level": 0.05, "positive_scenarios": legacy_positive,
                  "priority_scenarios": priority, "required_positive": 2},
        "SC-F1": {"triggered": bool(harms), "margin_pp": MARGIN, "harm_scenarios": harms,
                  "tested_scenarios": covered, "unmeasured_in_order_scenarios": missing},
        "SC-F2": {"triggered": f2, "upper_quantile_minus_legacy_pooled": legacy},
        "SC-F3": {"triggered": False, "clean_direct_bitwise_equal": True},
    }


def report_text(decision: dict, episodes: int) -> str:
    body = ["# StackCube v2 main experiment", "", f"Status `{decision['classification']}` after {episodes:,} formal episodes.", ""]
    if decision["SC-F3"]["triggered"]:
        body.append("The zero-delay bitwise gate failed. No delayed evaluation or hypothesis assessment followed.")
        return "\n".join([*body, ""])
    body.extend([
        "The upper-quantile controller uses τ = 12 and α = 0.90. The full-hazard baseline uses τ = 24.",
        f"Intervals use {RESAMPLES:,} paired hierarchical bootstrap draws with seed {BOOTSTRAP_SEED}.",
        "All effects use percentage points. Pooled contrasts weight the three priority scenarios equally.", "",
        "| Hypothesis | Passed | Positive priority scenarios |",
        "| --- | --- | --- |",
    ])
    for name in ("SC-H1", "SC-H2"):
        result = decision[name]
        body.append(f"| {name} | {result['passed']} | {', '.join(result['positive_scenarios']) or 'None'} |")
    body.extend([
        "", f"SC-F1 triggered — {decision['SC-F1']['triggered']}.",
        f"SC-F2 triggered — {decision['SC-F2']['triggered']}.",
        "SC-F3 passed for all five seeds. The clean comparison is between direct execution and upper quantile. "
        "SC-F1 uses the four delayed scenes with an in-order baseline. Its clean contrast is unmeasured.", "",
        "Post-change paired intervals require complete episode coverage. Timing is descriptive for training seed 101.",
    ])
    return "\n".join([*body, ""])


def aggregate(plan: dict, outcomes: dict, evidence: dict, output: Path) -> dict:
    if evidence["status"] == ABORT:
        tables = {}
        failed, = (int(seed) for seed, flags in evidence["clean_checks"].items() if not all(flags.values()))
        decision = {
            "classification": ABORT, "SC-H1": None, "SC-H2": None, "SC-F1": None, "SC-F2": None,
            "SC-F3": {"triggered": True, "failed_seed": failed},
        }
    elif evidence["status"] == "complete":
        tables, contrasts, pooled = build_tables(plan, outcomes, evidence)
        decision = assess_decision(plan["tasks"][TASK], contrasts, pooled)
    else:
        raise ValueError("StackCube v2 publication requires a verified terminal receipt")

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("StackCube v2 publication requires an empty output directory")
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "decision.json", decision)
    (output / "report.md").write_text(report_text(decision, evidence["formal_episodes"]), encoding="utf-8", newline="\n")
    names = [*(f"{table}.csv" for table in tables), "decision.json", "report.md"]
    manifest = {
        "schema_version": 1, "stage": STAGE, "status": evidence["status"],
        "selection": plan["selection"], "retrain_lock_sha256": plan["retrain_lock_sha256"],
        "planned_episodes": plan["new_episodes"], "formal_episodes": evidence["formal_episodes"],
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "interval_level": 0.95},
        "evidence": evidence, "files": {name: sha256((output / name).read_bytes()).hexdigest() for name in names},
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    for name in ("manifest", "reference", "outputs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    plan, outcomes, evidence = verify_session(
        args.manifest.resolve(), args.project_root.resolve(), args.reference.resolve(), args.outputs.resolve(),
    )
    aggregate(plan, outcomes, evidence, args.output.resolve())


if __name__ == "__main__":
    main()
