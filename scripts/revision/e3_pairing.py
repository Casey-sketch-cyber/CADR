"""Verify the E3 pairing before exposing any scores to the analysis."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from aggregate_p2b1 import GPU_FIELDS, RUNTIME_FIELDS, expected_episode_seeds
from aggregate_t6 import load_json, relative_file, validate_plan as validate_p2a_plan, validate_result
from prepare_e3 import (
    PREFLIGHT_SCENARIO, PREFLIGHT_SEED, REFERENCE_METHOD, SCENARIOS, load_plan,
)
from run_t6_batch import source_fingerprint


def method_key(item: dict) -> tuple:
    return item["seed"], (item["method_id"], item["tau"], item["alpha"])


def read_results(summary: dict, config: dict, item: dict) -> tuple[dict, dict]:
    scenes = tuple(item["scenarios"])
    key, method = item["evaluation_key"], item["evaluator_method"]
    privileged = item["method_id"] == "cadr_oracle_age"
    if (
        summary.get("deployment_parameter_updates") is not False
        or summary.get("included_privileged_cadr_oracle_age", False) is not privileged
        or summary.get("information_boundary") != "delayed_observation_and_revealed_acks_only"
        or summary.get("evaluation_methods") != [key]
        or set(summary["evaluations"]) != set(scenes)
    ):
        raise ValueError(f"invalid E3 result scope on Hopper seed {item['seed']}: {method}")
    seeds = expected_episode_seeds(config)
    configs = {scene["name"]: scene for scene in config["scenarios"]}
    results, returns = {}, {}
    for scene in scenes:
        row = summary["evaluations"][scene]
        if set(row) - {key, "wall_seconds"} or key not in row:
            raise ValueError(f"unexpected E3 result methods in {scene}")
        result = row[key]
        if (
            any(type(seed) is not int for seed in result["episode_seeds"])
            or any(type(length) is not int or length < 1 for length in result["episode_lengths"])
            or any(type(value) not in (int, float) for value in result["returns"])
        ):
            raise ValueError(f"invalid E3 raw episode record in {scene}")
        metrics = validate_result("hopper", configs[scene], seeds, method, privileged, result)
        results[scene], returns[scene] = result, metrics["raw_return"]
    return results, returns


def validate_config(plan: dict, config: dict, item: dict, paired: dict | None = None) -> None:
    if (
        config["seed"] != item["seed"]
        or config["eval_seed"] != plan["eval_seed"]
        or config["eval_episodes"] != plan["eval_episodes"]
        or config["evaluation_methods"] != [item["evaluation_key"]]
        or config["required_methods"] != [item["evaluator_method"]]
        or [scene["name"] for scene in config["scenarios"]] != list(item["scenarios"])
        or (item["tau"] is not None and config["posterior_decay_time"] != item["tau"])
        or (item["alpha"] is not None and config["age_quantile"] != item["alpha"])
        or (paired is not None and config["scenarios"] != paired["scenarios"])
    ):
        raise ValueError(f"invalid E3 pairing config for {method_key(item)}")


def validated_runtime(summary: dict, gpu: dict, packages: dict, tree: str) -> dict:
    runtime = {field: summary["runtime"][field] for field in RUNTIME_FIELDS}
    if (
        gpu["name"] != "Tesla T4"
        or runtime["device"] != gpu["name"]
        or runtime["torch"] != packages["torch"]
        or runtime["dynamics_rollout_dtype"] != "float32"
        or summary["local_source_provenance"]["tree_sha256"] != tree
    ):
        raise ValueError("E3 summary runtime or source differs from the pinned provenance")
    return runtime


def matches_runtime(identity: dict, pin: dict) -> bool:
    return (
        {key: identity["gpu"][key] for key in GPU_FIELDS} == pin["gpu"]
        and identity["package_versions"] == pin["package_versions"]
        and identity["source_tree_sha256"] == pin["source_tree_sha256"]
    )


def add_scores(scores: dict, item: dict, returns: dict) -> None:
    for scene, vector in returns.items():
        key = (*method_key(item), scene)
        if key in scores:
            raise ValueError(f"duplicate E3 score source for {key}")
        scores[key] = vector


def run_evidence(item: dict, **hashes: str) -> dict:
    fields = ("seed", "method_id", "tau", "alpha", "config_sha256")
    return {**{field: item[field] for field in fields}, **hashes}


def load_references(plan: dict, reference: Path, tuning: Path) -> tuple[dict, dict, dict]:
    """Read only the archive cells listed in the reviewed E3 plan."""
    reference, tuning = reference.resolve(), tuning.resolve()
    inventory = reference / "inventory"
    archived_plan, _ = load_json(inventory / "manifest.json", plan["p2a_plan_sha256"])
    batches = validate_p2a_plan(archived_plan)
    p2a_references, scores = {}, {}
    p2a_evidence, e2_evidence = [], []
    for item in plan["references"]:
        seed, method = item["seed"], item["method_id"]
        batch = batches["hopper", seed]
        original = next(run for run in batch["runs"] if run["method_id"] == method)
        directory = relative_file(reference / "outputs", item["batch_id"])
        receipt, receipt_hash = load_json(directory / "batch_receipt.json", item["receipt_sha256"])
        identity, record = receipt["identity"], receipt["runs"][method]
        if (
            receipt.get("schema_version") != 1 or receipt["phase"] != "complete"
            or record["phase"] != "complete"
            or identity["batch_id"] != item["batch_id"] or batch["batch_id"] != item["batch_id"]
            or identity["task"] != "hopper" or identity["training_seed"] != seed
            or identity["manifest_sha256"] != plan["p2a_plan_sha256"]
            or not matches_runtime(identity, item)
            or receipt["inputs"] != item["inputs"] or batch["inputs"] != item["inputs"]
            or receipt["run_plan"] != batch["runs"]
            or receipt["scenarios"] != list(SCENARIOS) or receipt["eval_episodes"] != plan["eval_episodes"]
            or any(original[field] != item[field] for field in ("config", "config_sha256", "evaluation_key"))
            or record["summary_sha256"] != item["summary_sha256"]
        ):
            raise ValueError(f"invalid P2a archive provenance for Hopper seed {seed}, {method}")
        item = {**item, "scenarios": list(SCENARIOS)}
        config, _ = load_json(relative_file(inventory, item["config"]), item["config_sha256"])
        validate_config(plan, config, item)
        summary, summary_hash = load_json(relative_file(directory, record["summary"]), item["summary_sha256"])
        runtime = validated_runtime(summary, item["gpu"], item["package_versions"], item["source_tree_sha256"])
        results, returns = read_results(summary, config, item)
        p2a_references[seed, method] = {
            **item, "config": config, "runtime": runtime, "results": results,
        }
        p2a_evidence.append(run_evidence(item, receipt_sha256=receipt_hash, summary_sha256=summary_hash))
        add_scores(scores, item, returns)

    baseline = p2a_references[PREFLIGHT_SEED, REFERENCE_METHOD]
    for item in p2a_references.values():
        paired = p2a_references[item["seed"], REFERENCE_METHOD]
        if (
            item["config"]["scenarios"] != paired["config"]["scenarios"]
            or any(item[field] != baseline[field] for field in ("runtime", "gpu", "package_versions"))
        ):
            raise ValueError(f"P2a archive has a different pairing or runtime for {method_key(item)}")

    for item in plan["e2_references"]:
        run_id = item["run_id"]
        paired = p2a_references[item["seed"], REFERENCE_METHOD]
        receipt, receipt_hash = load_json(relative_file(tuning, item["receipt"]), item["receipt_sha256"])
        identity, record = receipt["identity"], receipt["run_summaries"][run_id]
        if (
            receipt.get("schema_version") != 1 or receipt["phase"] != "complete"
            or receipt["preflight"]["status"] != "passed"
            or identity["manifest_sha256"] != plan["e2_plan_sha256"]
            or identity["p2a_plan_sha256"] != plan["p2a_plan_sha256"]
            or identity["git_commit"] != item["git_commit"]
            or not matches_runtime(identity, item)
            or item["inputs"] != paired["inputs"]
            or record["episodes"] != len(SCENARIOS) * plan["eval_episodes"]
            or record["summary_sha256"] != item["summary_sha256"]
        ):
            raise ValueError(f"invalid E2 archive provenance for {run_id}")
        config, _ = load_json(relative_file(tuning, item["archive_config"]), item["config_sha256"])
        validate_config(plan, config, item, paired["config"])
        summary, summary_hash = load_json(relative_file(tuning, item["summary"]), item["summary_sha256"])
        runtime = validated_runtime(summary, item["gpu"], item["package_versions"], item["source_tree_sha256"])
        if runtime != paired["runtime"]:
            raise ValueError(f"E2 archive has a different paired runtime for {run_id}")
        _, returns = read_results(summary, config, item)
        e2_evidence.append(run_evidence(item, receipt_sha256=receipt_hash, summary_sha256=summary_hash))
        add_scores(scores, item, returns)
    if len(scores) * plan["eval_episodes"] != plan["reference_episodes"]:
        raise ValueError("E3 archived sources have incorrect episode coverage")
    return p2a_references, {"p2a_references": p2a_evidence, "e2_references": e2_evidence}, scores


def verify_snapshot(directory: Path, config: dict, item: dict, summary: dict, tree: str) -> None:
    saved, _ = load_json(directory / "config.json")
    inputs, _ = load_json(directory / "inputs.json")
    assets = {asset["role"]: asset for asset in item["inputs"]}
    roles = {"base_checkpoint": "policy", "dynamics_checkpoint": "dynamics"}
    if (
        saved != config
        or inputs["include_cadr"] is not True
        or inputs["local_source_provenance"]["tree_sha256"] != tree
        or any(
            inputs[key]["sha256"] != assets[role]["sha256"]
            or inputs[key]["size_bytes"] != assets[role]["bytes"]
            or inputs[key]["path"] != summary[key]
            for key, role in roles.items()
        )
    ):
        raise ValueError(f"E3 output snapshot differs from the frozen inputs for {item['run_id']}")


def verify_preflight(
    plan: dict, manifest: Path, outputs: Path, references: tuple[dict, dict, dict],
    *, source_tree_sha256: str | None = None,
) -> dict:
    item = plan["preflight"]
    reference = references[0][PREFLIGHT_SEED, REFERENCE_METHOD]
    config, _ = load_json(relative_file(manifest.resolve().parent, item["config"]), item["config_sha256"])
    archived_config = dict(reference["config"], scenarios=[
        scene for scene in reference["config"]["scenarios"] if scene["name"] == PREFLIGHT_SCENARIO
    ])
    if (
        item["seed"] != PREFLIGHT_SEED or item["method_id"] != REFERENCE_METHOD
        or item["scenarios"] != [PREFLIGHT_SCENARIO] or item["inputs"] != reference["inputs"]
        or any(item[field] != reference[field] for field in ("evaluation_key", "evaluator_method"))
        or config != archived_config
    ):
        raise ValueError("E3 preflight config differs from the P2a archived in-order run")
    directory = relative_file(outputs.resolve(), f"preflight/{item['run_id']}")
    summary, summary_hash = load_json(directory / "summary.json")
    tree = source_tree_sha256 or summary["local_source_provenance"]["tree_sha256"]
    runtime = validated_runtime(summary, reference["gpu"], reference["package_versions"], tree)
    if runtime != reference["runtime"]:
        raise ValueError("E3 preflight runtime differs from the P2a archived in-order run")
    verify_snapshot(directory, config, item, summary, tree)
    results, returns = read_results(summary, config, item)
    candidate, archived = results[PREFLIGHT_SCENARIO], reference["results"][PREFLIGHT_SCENARIO]
    matched = {
        "episode_seeds_equal": candidate["episode_seeds"] == archived["episode_seeds"],
        "episode_lengths_equal": candidate["episode_lengths"] == archived["episode_lengths"],
        "returns_bitwise_equal": np.asarray(returns[PREFLIGHT_SCENARIO], dtype="<f8").tobytes()
        == np.asarray(archived["returns"], dtype="<f8").tobytes(),
    }
    if not all(matched.values()):
        failed = ", ".join(key for key, ok in matched.items() if not ok)
        raise ValueError(f"E3 preflight does not match P2a episodes: {failed}")
    return {
        "status": "passed", "training_seed": PREFLIGHT_SEED, "scenario": PREFLIGHT_SCENARIO,
        "episodes": plan["eval_episodes"], **matched, "summary_sha256": summary_hash,
        "reference_summary_sha256": reference["summary_sha256"],
    }


def load_runs(
    plan: dict, manifest: Path, outputs: Path, project_root: Path, references: tuple[dict, dict, dict],
    *, manifest_sha256: str,
) -> tuple[dict, dict]:
    manifest, outputs = manifest.resolve(), outputs.resolve()
    _, digest = load_json(manifest, manifest_sha256)
    receipt, receipt_hash = load_json(outputs / "execution_receipt.json")
    identity = receipt["identity"]
    baseline = references[0][PREFLIGHT_SEED, REFERENCE_METHOD]
    tree = identity["source_tree_sha256"]
    if (
        receipt.get("schema_version") != 1 or receipt["phase"] != "complete"
        or identity["manifest_sha256"] != digest
        or identity["p2a_plan_sha256"] != plan["p2a_plan_sha256"]
        or identity["e2_selection_sha256"] != plan["selection"]["sha256"]
        or {key: identity["gpu"][key] for key in GPU_FIELDS} != baseline["gpu"]
        or identity["package_versions"] != baseline["package_versions"]
        or not re.fullmatch(r"[0-9a-f]{40}", identity["git_commit"])
        or tree != source_fingerprint(project_root)
        or set(receipt["run_summaries"]) != {item["run_id"] for item in plan["runs"]}
    ):
        raise ValueError("incomplete or mismatched E3 execution receipt")
    preflight = verify_preflight(plan, manifest, outputs, references, source_tree_sha256=tree)
    if preflight != receipt.get("preflight"):
        raise ValueError("E3 execution receipt disagrees with the verified P2a preflight")

    scores = dict(references[2])
    run_records = []
    for item in plan["runs"]:
        run_id = item["run_id"]
        record = receipt["run_summaries"][run_id]
        reference = references[0][item["seed"], REFERENCE_METHOD]
        if item["inputs"] != reference["inputs"] or record["episodes"] != len(SCENARIOS) * plan["eval_episodes"]:
            raise ValueError(f"E3 run changes the archived input or episode count for {run_id}")
        config, _ = load_json(relative_file(manifest.parent, item["config"]), item["config_sha256"])
        validate_config(plan, config, item, reference["config"])
        directory = relative_file(outputs, run_id)
        summary, summary_hash = load_json(directory / "summary.json", record["summary_sha256"])
        verify_snapshot(directory, config, item, summary, tree)
        runtime = validated_runtime(summary, baseline["gpu"], baseline["package_versions"], tree)
        if runtime != reference["runtime"]:
            raise ValueError(f"E3 run changes the archived runtime for {run_id}")
        _, returns = read_results(summary, config, item)
        run_records.append(run_evidence(item, run_id=run_id, summary_sha256=summary_hash))
        add_scores(scores, item, returns)
    if len(scores) * plan["eval_episodes"] != plan["reference_episodes"] + plan["new_episodes"]:
        raise ValueError("E3 raw data do not cover the frozen worklist")
    evidence = {
        "schema_version": 1, "stage": "e3", "status": "complete",
        "manifest_sha256": digest, "execution_receipt_sha256": receipt_hash,
        "git_commit": identity["git_commit"], "source_tree_sha256": tree,
        "gpu": baseline["gpu"], "package_versions": baseline["package_versions"],
        "p2a_plan_sha256": plan["p2a_plan_sha256"], "p2a_evidence_sha256": plan["p2a_evidence_sha256"],
        "e2_plan_sha256": plan["e2_plan_sha256"], "e2_evidence_sha256": plan["e2_evidence_sha256"],
        "e2_selection_sha256": plan["selection"]["sha256"], "preflight": preflight,
        "new_episodes": plan["new_episodes"], "reference_episodes": plan["reference_episodes"],
        "runs": run_records, **references[1],
    }
    return evidence, scores


def load_verified_e3(
    manifest: Path, outputs: Path, reference: Path, project_root: Path, tuning: Path,
) -> tuple[dict, dict, dict]:
    plan, digest = load_plan(manifest, project_root=project_root)
    references = load_references(plan, reference, tuning)
    evidence, scores = load_runs(plan, manifest, outputs, project_root, references, manifest_sha256=digest)
    return plan, evidence, scores
