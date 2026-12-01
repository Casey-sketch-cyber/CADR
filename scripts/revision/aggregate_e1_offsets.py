"""Verify and summarize the E1 Hopper age-offset mechanism diagnostic."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from aggregate_p2b1 import (
    P2A_EVIDENCE_SHA256,
    expected_episode_seeds,
    load_public_evidence,
    result_arrays,
    summarize,
)
from aggregate_t6 import BOOTSTRAP_SEED, RESAMPLES, load_json, relative_file, write_csv, write_json
from prepare_e1 import EVAL_EPISODES, METHOD, OFFSETS, P2A_PLAN_SHA256, SCENARIOS, SEEDS, START, load_plan


COUNTERS = (
    "decision_steps", "offset_eligible_steps", "offset_gated_off_steps",
    "effective_offset_sum", "fully_clipped_steps",
)
CONTRASTS = ((-1, 1), (-2, 2))


def eligible_rates(counters: dict) -> dict:
    eligible = counters["offset_eligible_steps"]
    return {
        "mean_applied_offset": counters["effective_offset_sum"] / eligible if eligible else None,
        "fully_clipped_fraction": counters["fully_clipped_steps"] / eligible if eligible else None,
    }


def validate_diagnostics(result: dict, offset: int) -> dict:
    raw = result["age_offset_diagnostics"]
    counters = {key: raw[key] for key in COUNTERS}
    steps, eligible, gated, offset_sum, clipped = counters.values()
    if (
        any(type(count) is not int for count in counters.values())
        or steps != sum(result["episode_lengths"])
        or eligible < 0 or gated < 0 or eligible + gated != steps
        or not 0 <= clipped <= eligible
    ):
        raise ValueError(f"invalid E1 offset eligibility counts for {result['scenario']}")
    nonzero_steps = eligible - clipped
    signed_sum = -offset_sum if offset < 0 else offset_sum
    if not nonzero_steps <= signed_sum <= abs(offset) * nonzero_steps:
        raise ValueError(f"invalid E1 realized offset sum for {result['scenario']}")
    for key, expected in eligible_rates(counters).items():
        observed = raw[key]
        valid = observed is None if expected is None else (
            type(observed) in (int, float) and math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-12)
        )
        if not valid:
            raise ValueError(f"invalid E1 eligible-step rate {key} for {result['scenario']}")
    return counters


def load_runs(plan: dict, manifest: Path, manifest_hash: str, outputs: Path) -> tuple[dict, dict]:
    receipt, receipt_hash = load_json(outputs / "execution_receipt.json")
    identity = receipt["identity"]
    expected_ids = {item["run_id"] for item in plan["runs"]}
    published = load_public_evidence()
    baseline = next(
        row for row in published["batches"] if row["task"] == "hopper" and row["training_seed"] == SEEDS[0]
    )
    gpu = identity["gpu"]
    if (
        receipt.get("schema_version") != 1 or receipt["phase"] != "complete"
        or identity["manifest_sha256"] != manifest_hash or set(receipt["run_summaries"]) != expected_ids
        or not re.fullmatch(r"[0-9a-f]{40}", identity["git_commit"])
        or not re.fullmatch(r"[0-9a-f]{64}", identity["source_tree_sha256"])
        or gpu["name"] != baseline["gpu_model"]
        or identity["package_versions"] != baseline["package_versions"]
    ):
        raise ValueError("E1 receipt is incomplete or differs from the reviewed plan and Hopper runtime")
    runtime = {
        "device": gpu["name"], "torch": baseline["torch"], "cuda": baseline["cuda"],
        "dynamics_rollout_dtype": "float32",
    }
    runs, hashes = {}, []
    for item in plan["runs"]:
        run_id, seed, offset = (item[key] for key in ("run_id", "seed", "offset"))
        record = receipt["run_summaries"][run_id]
        if record["episodes"] != len(SCENARIOS) * EVAL_EPISODES:
            raise ValueError(f"wrong E1 episode count for {run_id}")
        config, _ = load_json(relative_file(manifest.resolve().parent, item["config"]), item["config_sha256"])
        summary, digest = load_json(relative_file(outputs.resolve(), f"{run_id}/summary.json"), record["summary_sha256"])
        if (
            summary["deployment_parameter_updates"] is not False
            or summary["evaluation_methods"] != [METHOD]
            or summary.get("included_privileged_cadr_oracle_age_offset") is not True
            or summary.get("information_boundary") != "privileged_selected_age_evaluation_only"
            or type(summary.get("oracle_age_offset")) is not int or summary["oracle_age_offset"] != offset
            or summary.get("oracle_age_offset_start") != START
            or set(summary["evaluations"]) != set(SCENARIOS)
            or summary["runtime"] != runtime
            or summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
        ):
            raise ValueError(f"E1 run provenance or evaluation scope mismatch for {run_id}")
        seeds = expected_episode_seeds(config)
        for scene in SCENARIOS:
            row = summary["evaluations"][scene]
            if set(row) - {METHOD, "wall_seconds"}:
                raise ValueError(f"unexpected E1 method in {run_id}/{scene}")
            samples = result_arrays(row[METHOD], scene, seeds, METHOD)
            counts = validate_diagnostics(row[METHOD], offset)
            runs[seed, offset, scene] = (samples, counts)
        hashes.append({
            "training_seed": seed, "offset": offset,
            "config_sha256": item["config_sha256"], "summary_sha256": digest,
        })
    evidence = {
        "schema_version": 1, "stage": "e1", "component": "age_offset", "status": "complete",
        "scenarios": list(SCENARIOS), "new_episodes": plan["new_episodes"], "manifest_sha256": manifest_hash,
        "execution_receipt_sha256": receipt_hash, "p2a_plan_sha256": P2A_PLAN_SHA256,
        "p2a_evidence_sha256": P2A_EVIDENCE_SHA256, "gpu_model": gpu["name"],
        "gpu_driver": gpu["driver_version"], "gpu_memory_mib": gpu["memory.total"],
        "package_versions": identity["package_versions"],
        "git_commit": identity["git_commit"], "source_tree_sha256": identity["source_tree_sha256"],
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "unit": "training_seed_then_episode_pair"},
        "runs": hashes,
    }
    return runs, evidence


def tables_for(runs: dict) -> tuple[list[dict], list[dict], list[dict]]:
    absolute, paired, diagnostics = [], [], []
    for scene in SCENARIOS:
        common = {
            "scenario": scene, "privileged": True, "training_seeds": "101 102",
            "episodes_per_seed": EVAL_EPISODES,
        }
        scores = {}
        for offset, _ in OFFSETS:
            samples, counts = zip(*(runs[seed, offset, scene] for seed in SEEDS), strict=True)
            scores[offset] = np.stack(samples)
            absolute.append({**common, "offset": offset, **summarize(scores[offset])})
            pooled = {key: sum(counter[key] for counter in counts) for key in COUNTERS}
            diagnostics.append({**common, "offset": offset, **pooled, **eligible_rates(pooled)})
        for minus, plus in CONTRASTS:
            paired.append({
                **common, "offset_left": minus, "offset_right": plus,
                **summarize(scores[minus] - scores[plus]),
            })
    return absolute, paired, diagnostics


def report_text(evidence: dict, paired: list[dict]) -> str:
    lines = [
        "# E1 Hopper age-offset mechanism diagnostic", "",
        f"{evidence['new_episodes']} privileged episodes on Tesla T4 use frozen Hopper checkpoints. "
        "Offsets start with the first arrival of a post-reset observation packet.", "",
        "Contrasts use raw episode return with two equal-weight training seeds and 95% paired hierarchical "
        "bootstrap intervals. This diagnostic reports mechanism evidence for the two reviewed scenes.", "",
        "| Scenario | Contrast | Mean [95% CI] | Seed 101 | Seed 102 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for row in paired:
        lines.append(
            f"| {row['scenario']} | R({row['offset_left']}) − R(+{row['offset_right']}) "
            f"| {row['mean']:.3f} [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] "
            f"| {row['seed101_mean']:.3f} | {row['seed102_mean']:.3f} |"
        )
    lines.extend([
        "", "The offset diagnostics pool sums and clipping counts only over eligible decisions. "
        "They also record the number of decisions before eligibility. A blank rate indicates zero eligible "
        "decisions across the pooled seeds.", "",
    ])
    return "\n".join(lines)


def aggregate(manifest: Path, outputs: Path, output: Path) -> dict:
    plan, digest = load_plan(manifest)
    runs, evidence = load_runs(plan, manifest, digest, outputs)
    absolute, paired, diagnostics = tables_for(runs)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("absolute.csv", absolute), ("paired.csv", paired), ("offset_diagnostics.csv", diagnostics)):
        write_csv(output / name, rows)
    write_json(output / "manifest.json", evidence)
    (output / "report.md").write_text(report_text(evidence, paired), encoding="utf-8")
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "outputs", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    evidence = aggregate(args.manifest, args.outputs, args.output)
    print(json.dumps({key: evidence[key] for key in ("stage", "status", "new_episodes")}))


if __name__ == "__main__":
    main()
