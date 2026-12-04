"""Verify E5 provenance, preflight gates, and paired Hopper return arrays."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from aggregate_p2b1 import GPU_FIELDS
from aggregate_t6 import load_json, relative_file
from e3_pairing import load_references, validated_runtime, verify_preflight, verify_snapshot
from prepare_e5 import EVAL_EPISODES, PREFLIGHT_SEED, REFERENCE_METHOD, SEEDS, load_plan
from prepare_e2 import EVAL_SEED as ARCHIVE_EVAL_SEED
from run_t6_batch import sha256, source_fingerprint


def hardware_reference(plan: dict, reference: Path) -> tuple[dict, dict, dict]:
    # E3's archive loader verifies the complete pinned P2a method before reading its gate scene.
    return load_references({
        "p2a_plan_sha256": plan["p2a_plan_sha256"], "eval_seed": ARCHIVE_EVAL_SEED,
        "eval_episodes": EVAL_EPISODES, "references": [plan["hardware_reference"]],
        "e2_references": [], "reference_episodes": 240,
    }, reference, reference)


def archive_runtime(reference: tuple[dict, dict, dict]) -> dict:
    return reference[0][PREFLIGHT_SEED, REFERENCE_METHOD]["runtime"]


def verify_hardware_gate(
    plan: dict, manifest: Path, outputs: Path, reference: tuple[dict, dict, dict], tree: str,
) -> dict:
    return verify_preflight(
        dict(plan, preflight=plan["hardware_preflight"]), manifest, outputs, reference,
        source_tree_sha256=tree,
    )


def read_episode_rows(document: dict, config: dict, item: dict) -> dict:
    episodes = config["eval_episodes"]
    key = item["evaluation_key"]
    scenes = item["scenarios"]
    if (
        document.get("deployment_parameter_updates") is not False
        or document.get("information_boundary") != "delayed_observation_and_revealed_acks_only"
        or document.get("included_privileged_cadr_oracle_age", False) is not False
        or document["evaluation_methods"] != [key] or set(document["evaluations"]) != set(scenes)
        or config["seed"] != item["seed"]
        or [row["name"] for row in config["scenarios"]] != scenes
    ):
        raise ValueError(f"unexpected E5 evaluation scope for {item['run_id']}")
    expected_seeds = [config["eval_seed"] + 100_003 * episode for episode in range(episodes)]
    rows = {}
    for scene in scenes:
        results = document["evaluations"][scene]
        if set(results) - {key, "wall_seconds"} or key not in results:
            raise ValueError(f"unexpected methods in E5 scene {scene}")
        result = results[key]
        returns = result["returns"]
        lengths = result["episode_lengths"]
        if (
            result["scenario"] != scene or result["method"] != item["evaluator_method"]
            or result["privileged_selected_age"] is not False or result["episodes"] != episodes
            or result["episode_seeds"] != expected_seeds or any(type(seed) is not int for seed in result["episode_seeds"])
            or len(returns) != episodes or len(lengths) != episodes
            or any(type(value) not in (int, float) for value in returns)
            or any(type(value) is not int or value < 1 for value in lengths)
            or not np.isfinite(returns).all()
        ):
            raise ValueError(f"invalid E5 paired episodes for {item['run_id']}/{scene}")
        rows[scene] = result
    return rows


def verified_unit(
    parent: Path, inventory: Path, item: dict, identity: dict, runtime: dict, expected_hash: str | None = None,
) -> tuple[dict, dict]:
    directory = relative_file(parent, item["run_id"])
    config, _ = load_json(relative_file(inventory, item["config"]), item["config_sha256"])
    document, digest = load_json(directory / "summary.json", expected_hash)
    tree = identity["source_tree_sha256"]
    verify_snapshot(directory, config, item, document, tree)
    if validated_runtime(document, identity["gpu"], identity["package_versions"], tree) != runtime:
        raise ValueError(f"E5 changes the verified execution runtime for {item['run_id']}")
    rows = read_episode_rows(document, config, item)
    return {"summary_sha256": digest, "episodes": len(rows) * config["eval_episodes"]}, rows


def match_episodes(candidate: dict, baseline: dict, count: int) -> dict:
    checks = {
        "episode_seeds_equal": candidate["episode_seeds"][:count] == baseline["episode_seeds"][:count],
        "episode_lengths_equal": candidate["episode_lengths"][:count] == baseline["episode_lengths"][:count],
        "returns_bitwise_equal": np.asarray(candidate["returns"][:count], dtype="<f8").tobytes()
        == np.asarray(baseline["returns"][:count], dtype="<f8").tobytes(),
    }
    if not all(checks.values()):
        bad = ", ".join(key for key, value in checks.items() if not value)
        raise ValueError(f"E5 task preflight differs between the two paired replays: {bad}")
    return checks


def verify_task_gate(plan: dict, inventory: Path, outputs: Path, identity: dict, runtime: dict) -> tuple[dict, dict]:
    records = {}
    cases = []
    for item in plan["task_preflights"]:
        record, rows = verified_unit(outputs / "task_preflight", inventory, item, identity, runtime)
        count = plan["task_preflight_episodes_each"]
        if record["episodes"] != count:
            raise ValueError("E5 task preflight used the wrong number of cases")
        records[item["run_id"]] = record
        case, = rows.values()
        cases.append(case)
    left, right = cases
    return {
        "status": "passed", "training_seed": SEEDS[0], "scenario": plan["scenarios"][0],
        "episodes_each": count, **match_episodes(left, right, count), "replays": records,
    }, left


def trace_digests(plan: dict) -> dict:
    return {item["trace_id"]: item["sha256"] for item in plan["traces"]}


def audit_sha256(plan: dict, project_root: Path) -> str:
    return sha256(relative_file(project_root.resolve(), plan["audit"]))


def load_verified_e5(manifest: Path, outputs: Path, reference: Path, project_root: Path) -> tuple[dict, dict, dict]:
    manifest, outputs, project_root = manifest.resolve(), outputs.resolve(), project_root.resolve()
    plan, digest = load_plan(manifest, project_root)
    receipt, receipt_hash = load_json(outputs / "execution_receipt.json")
    identity = receipt["identity"]
    gpu = {key: identity["gpu"][key] for key in GPU_FIELDS}
    pin = plan["hardware_reference"]
    if (
        receipt["schema_version"] != 1 or receipt["phase"] != "complete"
        or identity["manifest_sha256"] != digest or identity["p2a_plan_sha256"] != plan["p2a_plan_sha256"]
        or identity["selection_sha256"] != plan["selection"]["sha256"]
        or identity["trace_audit_sha256"] != audit_sha256(plan, project_root)
        or identity["trace_sha256"] != trace_digests(plan)
        or identity["source_tree_sha256"] != source_fingerprint(project_root)
        or not re.fullmatch(r"[0-9a-f]{40}", identity["git_commit"])
        or gpu != pin["gpu"] or identity["package_versions"] != pin["package_versions"]
        or set(receipt["run_summaries"]) != {item["run_id"] for item in plan["runs"]}
    ):
        raise ValueError("E5 execution receipt does not match the reviewed, complete trace worklist")
    archive = hardware_reference(plan, reference)
    tree = identity["source_tree_sha256"]
    hardware = verify_hardware_gate(plan, manifest, outputs, archive, tree)
    runtime = archive_runtime(archive)
    task, repeat = verify_task_gate(plan, manifest.parent, outputs, identity, runtime)
    if hardware != receipt["hardware_preflight"] or task != receipt["task_preflight"]:
        raise ValueError("E5 execution receipt differs from the independently verified gates")

    scores, records = {}, []
    for item in plan["runs"]:
        run_id = item["run_id"]
        recorded = receipt["run_summaries"][run_id]
        result, rows = verified_unit(outputs, manifest.parent, item, identity, runtime, recorded["summary_sha256"])
        if result != recorded or result["episodes"] != len(plan["scenarios"]) * EVAL_EPISODES:
            raise ValueError(f"wrong E5 coverage or digest for {run_id}")
        if item["method_id"] == REFERENCE_METHOD and item["seed"] == SEEDS[0]:
            match_episodes(rows[task["scenario"]], repeat, task["episodes_each"])
        for scene, values in rows.items():
            key = item["seed"], item["method_id"], scene
            if key in scores:
                raise ValueError(f"duplicate E5 score for {key}")
            scores[key] = np.asarray(values["returns"], dtype=np.float64)
        records.append({**{key: item[key] for key in ("run_id", "seed", "method_id", "tau", "alpha", "config_sha256")},
                        **result})
    if len(scores) * EVAL_EPISODES != plan["new_episodes"]:
        raise ValueError("E5 final returns do not cover the full worklist")
    evidence = {
        "manifest_sha256": digest, "execution_receipt_sha256": receipt_hash,
        "git_commit": identity["git_commit"], "source_tree_sha256": tree, "gpu": gpu,
        "package_versions": identity["package_versions"], "p2a_plan_sha256": plan["p2a_plan_sha256"],
        "p2a_evidence_sha256": plan["p2a_evidence_sha256"], "trace_audit_sha256": identity["trace_audit_sha256"],
        "trace_sha256": identity["trace_sha256"], "hardware_preflight": hardware, "task_preflight": task,
        "new_episodes": plan["new_episodes"], "runs": records,
    }
    return plan, evidence, scores
