"""Verify the E2 Hopper run and select the preregistered decay and quantile."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re

import numpy as np

from aggregate_p2b1 import GPU_FIELDS, RUNTIME_FIELDS, expected_episode_seeds, load_public_evidence, summarize
from aggregate_t6 import (
    BOOTSTRAP_SEED, RESAMPLES, load_json, relative_file, validate_plan as validate_p2a_plan,
    validate_result, write_csv, write_json,
)
from prepare_e2 import (
    DECISION_SCENARIOS, EVAL_EPISODES, EVAL_SEED, P2A_EVIDENCE_SHA256, P2A_PLAN_SHA256,
    REFERENCE_METHOD, SCENARIOS, SEEDS, load_plan,
)


def read_results(summary: dict, config: dict, evaluation_key: str, evaluator_method: str) -> tuple[dict, dict]:
    if (
        summary.get("deployment_parameter_updates") is not False
        or summary.get("information_boundary") != "delayed_observation_and_revealed_acks_only"
        or summary.get("evaluation_methods") != [evaluation_key]
        or set(summary["evaluations"]) != set(SCENARIOS)
    ):
        raise ValueError("invalid E2 result scope or information boundary")
    seeds = expected_episode_seeds(config)
    scenarios = {scene["name"]: scene for scene in config["scenarios"]}
    results, returns = {}, {}
    for name in SCENARIOS:
        row = summary["evaluations"][name]
        if set(row) - {evaluation_key, "wall_seconds"}:
            raise ValueError(f"unexpected secondary E2 result in {name}")
        result = row[evaluation_key]
        if (
            any(type(seed) is not int for seed in result["episode_seeds"])
            or any(type(length) is not int or length < 1 for length in result["episode_lengths"])
            or any(type(value) not in (int, float) for value in result["returns"])
        ):
            raise ValueError(f"invalid E2 raw episode record in {name}")
        metrics = validate_result("hopper", scenarios[name], seeds, evaluator_method, False, result)
        results[name], returns[name] = result, metrics["raw_return"]
    return results, returns


def load_references(reference: Path) -> dict[int, dict]:
    root = reference.resolve()
    inventory = root / "inventory"
    archived_plan, _ = load_json(inventory / "manifest.json", P2A_PLAN_SHA256)
    batches = validate_p2a_plan(archived_plan)
    evidence = load_public_evidence()
    if evidence["plan_sha256"] != P2A_PLAN_SHA256 or evidence["verified_episodes"] != 13200:
        raise ValueError("published P2a evidence has unexpected source or coverage")
    public = {row["training_seed"]: row for row in evidence["batches"] if row["task"] == "hopper"}
    references = {}
    for seed in SEEDS:
        batch = batches["hopper", seed]
        batch_id = batch["batch_id"]
        record = public[seed]
        authority = record["methods"][REFERENCE_METHOD]
        method = next(item for item in batch["runs"] if item["method_id"] == REFERENCE_METHOD)
        config, _ = load_json(relative_file(inventory, method["config"]), method["config_sha256"])
        output_batch = root / "outputs" / batch_id
        receipt, receipt_hash = load_json(output_batch / "batch_receipt.json", record["receipt_sha256"])
        identity = receipt["identity"]
        run = receipt["runs"][REFERENCE_METHOD]
        summary, summary_hash = load_json(
            relative_file(output_batch, run["summary"]), authority["summary_sha256"],
        )
        gpu = {key: identity["gpu"][key] for key in GPU_FIELDS}
        runtime = {key: summary["runtime"][key] for key in RUNTIME_FIELDS}
        if (
            record["status"] != "complete" or receipt["phase"] != "complete" or run["phase"] != "complete"
            or identity["batch_id"] != batch_id or identity["task"] != "hopper"
            or identity["training_seed"] != seed or identity["manifest_sha256"] != P2A_PLAN_SHA256
            or receipt["inputs"] != batch["inputs"] or receipt["run_plan"] != batch["runs"]
            or method["config_sha256"] != authority["config_sha256"] or summary_hash != run["summary_sha256"]
            or identity["source_tree_sha256"] != record["source_tree_sha256"]
            or summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
            or gpu != {
                "name": record["gpu_model"], "memory.total": record["gpu_memory_mib"],
                "driver_version": record["driver"],
            }
            or identity["package_versions"] != record["package_versions"]
            or config["seed"] != seed or config["eval_seed"] != EVAL_SEED
            or config["age_decision_rule"] != REFERENCE_METHOD or config["eval_episodes"] != EVAL_EPISODES
            or tuple(scene["name"] for scene in config["scenarios"]) != tuple(SCENARIOS)
            or config["evaluation_methods"] != [method["evaluation_key"]]
            or config["required_methods"] != [authority["evaluator_method"]]
            or runtime["device"] != gpu["name"] or runtime["torch"] != record["torch"]
            or runtime["cuda"] != record["cuda"] or runtime["dynamics_rollout_dtype"] != "float32"
        ):
            raise ValueError(f"invalid archived in-order reference for Hopper seed {seed}")
        results, returns = read_results(summary, config, method["evaluation_key"], authority["evaluator_method"])
        descriptor = {
            "seed": seed, "batch_id": batch_id, "method_id": REFERENCE_METHOD,
            "evaluation_key": method["evaluation_key"], "evaluator_method": authority["evaluator_method"],
            "config": method["config"], "config_sha256": method["config_sha256"],
            "receipt_sha256": receipt_hash, "summary_sha256": summary_hash,
            "source_tree_sha256": identity["source_tree_sha256"], "gpu": gpu,
            "package_versions": identity["package_versions"], "inputs": batch["inputs"],
        }
        references[seed] = {
            **descriptor, "descriptor": descriptor, "config": config, "runtime": runtime,
            "results": results, "returns": returns,
        }
    for field in ("gpu", "runtime", "package_versions"):
        if any(references[seed][field] != references[SEEDS[0]][field] for seed in SEEDS):
            raise ValueError(f"archived E2 references have mixed {field}")
    return references


def load_runs(plan: dict, manifest: Path, digest: str, outputs: Path, references: dict) -> tuple[dict, dict]:
    receipt, receipt_hash = load_json(outputs / "execution_receipt.json")
    identity = receipt["identity"]
    baseline = references[SEEDS[0]]
    if (
        receipt.get("schema_version") != 1 or receipt["phase"] != "complete"
        or identity["manifest_sha256"] != digest or identity["p2a_plan_sha256"] != P2A_PLAN_SHA256
        or set(receipt["run_summaries"]) != {run["run_id"] for run in plan["runs"]}
        or any(identity["gpu"][key] != baseline["gpu"][key] for key in GPU_FIELDS)
        or identity["package_versions"] != baseline["package_versions"]
        or not re.fullmatch(r"[0-9a-f]{40}", identity["git_commit"])
        or not re.fullmatch(r"[0-9a-f]{64}", identity["source_tree_sha256"])
    ):
        raise ValueError("incomplete E2 receipt or a mismatch with the archived runtime")
    runs, hashes = {}, []
    for item in plan["runs"]:
        run_id, seed = item["run_id"], item["seed"]
        expected = receipt["run_summaries"][run_id]
        if expected["episodes"] != len(SCENARIOS) * EVAL_EPISODES or item["inputs"] != references[seed]["inputs"]:
            raise ValueError(f"unexpected E2 coverage or frozen inputs for {run_id}")
        config, _ = load_json(relative_file(manifest.resolve().parent, item["config"]), item["config_sha256"])
        if (
            config["eval_seed"] != references[seed]["config"]["eval_seed"]
            or config["scenarios"] != references[seed]["config"]["scenarios"]
        ):
            raise ValueError(f"E2 run changes the archived pairing for {run_id}")
        summary, summary_hash = load_json(
            relative_file(outputs.resolve(), f"{run_id}/summary.json"), expected["summary_sha256"],
        )
        if (
            {key: summary["runtime"][key] for key in RUNTIME_FIELDS} != references[seed]["runtime"]
            or summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
        ):
            raise ValueError(f"different E2 runtime or source tree for {run_id}")
        _, returns = read_results(summary, config, item["evaluation_key"], item["evaluator_method"])
        runs[item["method_id"], item["tau"], item["alpha"], seed] = returns
        hashes.append({
            "run_id": run_id, "training_seed": seed, "method_id": item["method_id"],
            "tau": item["tau"], "alpha": item["alpha"],
            "config_sha256": item["config_sha256"], "summary_sha256": summary_hash,
        })
    provenance = {
        "schema_version": 1, "stage": "e2", "status": "complete",
        "manifest_sha256": digest, "execution_receipt_sha256": receipt_hash,
        "p2a_plan_sha256": P2A_PLAN_SHA256, "p2a_evidence_sha256": P2A_EVIDENCE_SHA256,
        "git_commit": identity["git_commit"], "source_tree_sha256": identity["source_tree_sha256"],
        "gpu": baseline["gpu"], "package_versions": identity["package_versions"],
        "new_episodes": plan["new_episodes"], "reference_episodes": plan["reference_episodes"],
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "unit": "training_seed_then_episode_pair"},
        "references": [
            {
                "training_seed": seed, "method_id": REFERENCE_METHOD,
                **{key: value[key] for key in ("receipt_sha256", "config_sha256", "summary_sha256")},
            }
            for seed, value in references.items()
        ],
        "runs": hashes,
    }
    return runs, provenance


def exact_score(scores: dict, baseline: dict) -> Fraction:
    # Every scene has the same number of matched episodes in each training seed.
    # Exact arithmetic distinguishes genuinely tied scores from displayed ties.
    total = Fraction()
    count = 0
    for scene in DECISION_SCENARIOS:
        for candidate, reference in zip(scores[scene].flat, baseline[scene].flat, strict=True):
            total += Fraction(float(candidate)) - Fraction(float(reference))
            count += 1
    return total / count


def select_parameters(scores: dict, baseline: dict) -> list[dict]:
    ranked = sorted(
        ((exact_score(values, baseline), alpha, tau)
         for (method, tau, alpha), values in scores.items() if method == "upper_quantile"),
        reverse=True,
    )
    return [
        {
            "rank": rank, "tau": tau, "alpha": alpha, "mean_paired_return_delta": float(score),
            "score_numerator": score.numerator, "score_denominator": score.denominator,
        }
        for rank, (score, alpha, tau) in enumerate(ranked, start=1)
    ]


def tables_for(plan: dict, scores: dict, baseline: dict) -> tuple[list[dict], list[dict]]:
    absolute, paired = [], []
    for scene in SCENARIOS:
        common = {
            "scenario": scene, "selection_scenario": scene in DECISION_SCENARIOS,
            "training_seeds": "101 102", "episodes_per_seed": EVAL_EPISODES,
            "endpoint": "raw_return",
        }
        absolute.append({
            **common, "method_id": REFERENCE_METHOD, "tau": None, "alpha": None,
            "scope": "archived_baseline", **summarize(baseline[scene]),
        })
        for (method, tau, alpha), values in scores.items():
            entry = {
                **common, "method_id": method, "tau": tau, "alpha": alpha,
                "scope": "selection_grid" if method == plan["selection_rule"]["method_id"] else "mechanism_control",
            }
            absolute.append({**entry, **summarize(values[scene])})
            paired.append({**entry, "baseline": REFERENCE_METHOD, **summarize(values[scene] - baseline[scene])})
    return absolute, paired


def report_text(selection: dict, provenance: dict) -> str:
    chosen = selection["selected"]
    lines = [
        "# E2 Hopper decay and quantile selection", "",
        f"The analysis verifies {provenance['new_episodes']} newly evaluated episodes and "
        f"{provenance['reference_episodes']} archived in-order episodes on Tesla T4. "
        "The two selection training seeds are 101 and 102.", "",
        f"**Selected decay τ={chosen['tau']} and quantile α={chosen['alpha']}.** "
        "The score is the equal-weight paired raw return difference against in-order age across "
        "the four preregistered scenarios and both seeds. Exact ties prefer larger α, then larger τ.", "",
        "| Rank | Decay τ | Quantile α | Mean paired return difference |",
        "| ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {entry['rank']} | {entry['tau']} | {entry['alpha']} | {entry['mean_paired_return_delta']:.6f} |"
        for entry in selection["ranked_grid"]
    )
    lines.extend([
        "", "The absolute and paired tables cover all 12 scenarios. The τ=12 ACK-MAP and full hazard "
        "rows are descriptive mechanism controls. The preregistered grid alone determines the locked "
        "tuple. The later five-seed ACK-MAP contrast uses the τ=48 method.", "",
    ])
    return "\n".join(lines)


def aggregate(manifest: Path, outputs: Path, reference: Path, output: Path) -> dict:
    plan, digest = load_plan(manifest)
    references = load_references(reference)
    if plan["references"] != [references[seed]["descriptor"] for seed in SEEDS]:
        raise ValueError("E2 plan reference signatures disagree with the verified archive")
    runs, provenance = load_runs(plan, manifest, digest, outputs, references)
    choices = list(dict.fromkeys((item["method_id"], item["tau"], item["alpha"]) for item in plan["runs"]))
    scores = {
        choice: {scene: np.stack([runs[(*choice, seed)][scene] for seed in SEEDS]) for scene in SCENARIOS}
        for choice in choices
    }
    baseline = {scene: np.stack([references[seed]["returns"][scene] for seed in SEEDS]) for scene in SCENARIOS}
    ranked = select_parameters(scores, baseline)
    selection = {
        "schema_version": 1, "stage": "e2", "manifest_sha256": digest,
        "execution_receipt_sha256": provenance["execution_receipt_sha256"],
        "decision_scenarios": list(DECISION_SCENARIOS), "training_seeds": list(SEEDS),
        "tie_break": plan["selection_rule"]["tie_break"],
        "selected": {key: value for key, value in ranked[0].items() if key != "rank"},
        "ranked_grid": ranked,
    }
    absolute, paired = tables_for(plan, scores, baseline)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "absolute.csv", absolute)
    write_csv(output / "paired.csv", paired)
    write_json(output / "manifest.json", provenance)
    write_json(output / "selection.json", selection)
    (output / "report.md").write_text(report_text(selection, provenance), encoding="utf-8")
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "outputs", "reference", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    selection = aggregate(args.manifest, args.outputs, args.reference, args.output)
    print(json.dumps(selection["selected"]))


if __name__ == "__main__":
    main()
