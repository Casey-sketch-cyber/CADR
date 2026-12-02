"""Materialize the reviewed D-M4-prime Hopper trace diagnostic plan."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from prepare_e2 import (
    EVAL_EPISODES, EVAL_SEED, P2A_EVIDENCE, P2A_EVIDENCE_SHA256, P2A_PLAN, P2A_PLAN_SHA256,
    SEEDS, archived_json, archived_method, canonical_digest,
)
from prepare_t6 import write_config


ROOT = Path(__file__).resolve().parents[2]
RUNS = (
    ("clean_delay_0", "direct"),
    ("fixed_delay_8", "cadr_oracle_age"),
    ("fixed_delay_16", "cadr_oracle_age"),
)
E1_RECEIPT = Path("results/revision/E1/dynamics/dynamics_receipt.json")
E1_RECEIPT_SHA256 = "4f19e83ba787a21aedbb486c70b4941511ae9e0a00471c4ab68c6725a4a18b72"
E1_CSV = E1_RECEIPT.with_name("dynamics_horizon_mse.csv")


def e1_dynamics_evidence(project_root: Path, batches: dict[int, dict]) -> dict:
    receipt = archived_json(project_root / E1_RECEIPT, E1_RECEIPT_SHA256)
    inputs = {
        str(seed): {
            row["role"]: {key: row[key] for key in ("bytes", "sha256")}
            for row in batches[seed]["inputs"]
        }
        for seed in SEEDS
    }
    csv_digest = receipt["outputs"][E1_CSV.name]
    csv_content = (project_root / E1_CSV).read_bytes().replace(b"\r\n", b"\n")
    if (
        receipt["schema_version"] != 1 or receipt["training_seeds"] != list(SEEDS)
        or receipt["dataset_id"] != "mujoco/hopper/medium-v0" or receipt["maximum_horizon"] != 16
        or receipt["p2a_plan_sha256"] != P2A_PLAN_SHA256 or receipt["inputs"] != inputs
        or sha256(csv_content).hexdigest() != csv_digest
    ):
        raise ValueError("published E1 dynamics evidence does not match the frozen Hopper inputs or curve")
    return {
        "receipt": E1_RECEIPT.as_posix(), "receipt_sha256": E1_RECEIPT_SHA256,
        "csv": E1_CSV.as_posix(), "csv_sha256": csv_digest,
        "dataset_id": receipt["dataset_id"], "maximum_horizon": receipt["maximum_horizon"],
    }


def p2a_reference(batch: dict, source: dict, config: dict, public: dict) -> dict:
    method = source["method_id"]
    observed = public["methods"][method]
    evaluator_method, = config["required_methods"]
    if (
        public["status"] != "complete" or public["batch_id"] != batch["batch_id"]
        or public["gpu_model"] != "Tesla T4"
        or observed["evaluation_key"] != source["evaluation_key"]
        or observed["evaluator_method"] != evaluator_method
        or observed["config_sha256"] != source["config_sha256"]
    ):
        raise ValueError(f"published P2a {method} evidence differs for {batch['batch_id']}")
    return {
        "seed": batch["training_seed"], "batch_id": batch["batch_id"], "method_id": method,
        "evaluation_key": source["evaluation_key"], "evaluator_method": evaluator_method,
        "config": source["config"], "config_sha256": source["config_sha256"],
        "receipt_sha256": public["receipt_sha256"], "summary_sha256": observed["summary_sha256"],
        "source_tree_sha256": public["source_tree_sha256"],
        "gpu": {
            "name": public["gpu_model"], "memory.total": public["gpu_memory_mib"],
            "driver_version": public["driver"],
        },
        "package_versions": public["package_versions"], "inputs": batch["inputs"],
    }


def reviewed_plan(project_root: Path) -> tuple[dict, dict[str, dict]]:
    p2a = archived_json(project_root / P2A_PLAN, P2A_PLAN_SHA256)
    evidence = archived_json(project_root / P2A_EVIDENCE, P2A_EVIDENCE_SHA256)
    if evidence["plan_sha256"] != P2A_PLAN_SHA256 or evidence["verified_episodes"] != 13_200:
        raise ValueError("published P2a evidence has unexpected plan digest or coverage")
    batches = {row["training_seed"]: row for row in p2a["batches"] if row["task"] == "hopper"}
    public = {row["training_seed"]: row for row in evidence["batches"] if row["task"] == "hopper"}
    runs, configs, references = [], {}, []
    for seed in SEEDS:
        batch = batches[seed]
        template = archived_json(project_root / batch["source_config"], batch["source_config_sha256"])
        archived = {}
        for method in dict.fromkeys(method for _, method in RUNS):
            config, source = archived_method(template, batch, method)
            reference = p2a_reference(batch, source, config, public[seed])
            archived[method] = (config, reference)
            references.append(reference)
        for scenario, method in RUNS:
            config, reference = archived[method]
            selected = [item for item in config["scenarios"] if item["name"] == scenario]
            if len(selected) != 1:
                raise ValueError(f"P2a {method} does not define exactly one {scenario} scenario")
            sliced = dict(config, scenarios=selected)
            run_id = f"hopper_seed{seed}_{scenario}_{method}"
            runs.append({
                "run_id": run_id, "seed": seed, "method_id": method, "scenarios": [scenario],
                "evaluation_key": reference["evaluation_key"], "evaluator_method": reference["evaluator_method"],
                "config": f"configs/{run_id}.json", "config_sha256": canonical_digest(sliced),
                "inputs": batch["inputs"],
            })
            configs[run_id] = sliced
    if any(
        reference[key] != references[0][key]
        for reference in references[1:]
        for key in ("gpu", "package_versions")
    ):
        raise ValueError("published P2a D-M4-prime references use different hardware or software")
    return {
        "schema_version": 1, "stage": "dm4prime", "p2a_plan_sha256": P2A_PLAN_SHA256,
        "p2a_evidence_sha256": P2A_EVIDENCE_SHA256, "scenarios": [scenario for scenario, _ in RUNS],
        "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES,
        "new_episodes": len(runs) * EVAL_EPISODES,
        "e1_dynamics": e1_dynamics_evidence(project_root, batches), "references": references, "runs": runs,
    }, configs


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    for run in plan["runs"]:
        write_config(output / run["config"], configs[run["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(path: Path, project_root: Path = ROOT) -> tuple[dict, str]:
    expected, _ = reviewed_plan(project_root)
    digest = canonical_digest(expected)
    plan = archived_json(path, digest)
    inventory = path.resolve().parent
    for run in plan["runs"]:
        config = (inventory / run["config"]).resolve()
        if not config.is_relative_to(inventory):
            raise ValueError(f"D-M4-prime config escapes the plan directory: {config}")
        archived_json(config, run["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(json.dumps({key: plan[key] for key in ("stage", "new_episodes")}))


if __name__ == "__main__":
    main()
