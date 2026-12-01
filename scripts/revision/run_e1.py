#!/usr/bin/env python3
"""Run the two reviewed E1 mechanism diagnostics on one Colab T4."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from aggregate_e1_offsets import aggregate
from aggregate_p2b1 import load_references
from prepare_e1 import NEW_EPISODES, START, load_plan
from run_p2b1 import run_method
from run_t6_batch import (
    evaluator_environment, gpu_fingerprint, lock_batch, output_path, read_json,
    relative_file, require_hash, runtime_versions, source_fingerprint, write_receipt,
)


def bind_runs(args: argparse.Namespace, plan: dict) -> list[dict]:
    validated = set()
    runs = []
    for item in plan["runs"]:
        inputs = {}
        for row in item["inputs"]:
            path = relative_file(args.project_root, row["path"])
            identity = (path, row["sha256"])
            if identity not in validated:
                require_hash(*identity)
                validated.add(identity)
            inputs.setdefault(row["role"], []).append(identity)
        config = relative_file(args.manifest.parent, item["config"])
        require_hash(config, item["config_sha256"])
        runs.append({
            "item": item, "config_path": config, "config": read_json(config), "inputs": inputs,
        })
    return runs


def verify_dynamics(target: Path, identity: dict) -> None:
    proof = read_json(target / "dynamics_receipt.json")
    expected = {"dynamics_horizon_mse.csv", "dynamics_horizon_mse.pdf"}
    if (proof.get("schema_version") != 1 or proof.get("training_seeds") != [101, 102]
        or proof.get("maximum_horizon") != 16 or set(proof["outputs"]) != expected
        or proof["package_source_tree_sha256"] != identity["source_tree_sha256"]
        or proof["runtime"]["device"] != identity["gpu"]["name"]):
        raise ValueError("E1 dynamics receipt differs from the reviewed run identity")
    for name, digest in proof["outputs"].items():
        require_hash(relative_file(target, name), digest)


def dynamics_command(args: argparse.Namespace, parent: Path, env: dict, identity: dict) -> None:
    target = output_path(parent, "dynamics")
    if target.exists():
        verify_dynamics(target, identity)
        return
    plot_env = dict(env)
    if args.plot_deps is not None:
        plot_env["PYTHONPATH"] += os.pathsep + str(args.plot_deps)
    plot_env["MPLBACKEND"] = "Agg"
    with TemporaryDirectory(prefix=".e1-dynamics-", dir=parent) as temp:
        staging = Path(temp) / "dynamics"
        with output_path(parent, "dynamics.log").open("ab") as log:
            subprocess.run(
                [str(args.python), "-B", str(args.project_root / "scripts/revision/evaluate_e1_dynamics.py"),
                 "--project-root", str(args.project_root), "--output", str(staging), "--device", "cuda"],
                cwd=args.project_root, env=plot_env, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        verify_dynamics(staging, identity)
        staging.replace(target)


def run_e1(args: argparse.Namespace) -> Path:
    plan, manifest_digest = load_plan(args.manifest, project_root=args.project_root)
    references = load_references(args.reference)
    gpu = gpu_fingerprint()
    packages = runtime_versions(args.python)
    if gpu["name"] != "Tesla T4" or any(packages != r["package_versions"] for r in references.values()):
        raise ValueError("E1 requires the reviewed T4 class and pinned Hopper packages")
    identity = {
        "manifest_sha256": manifest_digest,
        "source_tree_sha256": source_fingerprint(args.project_root),
        "gpu": gpu,
        "package_versions": packages,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.project_root, text=True,
        ).strip(),
    }
    runs = bind_runs(args, plan)
    parent = args.outputs
    parent.mkdir(parents=True, exist_ok=True)
    offset_args = argparse.Namespace(**(vars(args) | {"outputs": output_path(parent, "offset_runs")}))
    offset_args.outputs.mkdir(exist_ok=True)
    receipt_path = output_path(offset_args.outputs, "execution_receipt.json")
    pipeline_path = output_path(parent, "e1_status.json")

    with lock_batch(parent) as lock_fd:
        receipt = read_json(receipt_path) if receipt_path.exists() else {
            "schema_version": 1, "identity": identity, "run_summaries": {},
        }
        if receipt["identity"] != identity:
            raise ValueError("continuing E1 requires the same reviewed inputs and Colab session")
        if pipeline_path.exists() and read_json(pipeline_path)["phase"] == "complete":
            verify_dynamics(output_path(parent, "dynamics"), identity)
            return pipeline_path
        offset_receipt = receipt
        pipeline = {"schema_version": 1, "identity": identity, "phase": "offsets"}
        write_receipt(pipeline_path, pipeline)
        try:
            env = evaluator_environment(offset_args.outputs, args.project_root)
            if offset_receipt.get("phase") != "complete":
                offset_receipt.update(phase="running")
                offset_receipt.pop("error", None)
                for run in runs:
                    run_id = run["item"]["run_id"]
                    offset_receipt["active_run"] = run_id
                    write_receipt(receipt_path, offset_receipt)
                    run_method(offset_args, run, identity, offset_receipt, lock_fd, env)
                    summary = read_json(offset_args.outputs / run_id / "summary.json")
                    if summary.get("oracle_age_offset_start") != START:
                        raise ValueError(f"inconsistent first-arrival mode for {run_id}")
                    write_receipt(receipt_path, offset_receipt)
            require_hash(args.manifest, manifest_digest)
            for path, digest in {pair for run in runs for records in run["inputs"].values() for pair in records}:
                require_hash(path, digest)
            if gpu_fingerprint() != gpu or source_fingerprint(args.project_root) != identity["source_tree_sha256"]:
                raise RuntimeError("E1 GPU or source changed during offset evaluation")
            if sum(r["episodes"] for r in offset_receipt["run_summaries"].values()) != NEW_EPISODES:
                raise ValueError("E1 offset receipt has an incomplete episode count")
            if offset_receipt.get("phase") != "complete":
                offset_receipt.pop("active_run", None)
                offset_receipt["phase"] = "complete"
                write_receipt(receipt_path, offset_receipt)
            pipeline["phase"] = "summarizing_offsets"
            write_receipt(pipeline_path, pipeline)
            aggregate(args.manifest, offset_args.outputs, output_path(parent, "offset_summary"))
            pipeline["phase"] = "dynamics"
            write_receipt(pipeline_path, pipeline)
            dynamics_command(args, parent, env, identity)
            if gpu_fingerprint() != gpu or source_fingerprint(args.project_root) != identity["source_tree_sha256"]:
                raise RuntimeError("E1 GPU or source changed during the dynamics diagnostic")
            pipeline.update(phase="complete", verified_offset_episodes=NEW_EPISODES)
        except BaseException as error:
            detail = f"{type(error).__name__}: {error}"
            if offset_receipt.get("phase") != "complete":
                offset_receipt.update(phase="failed", error=detail)
                write_receipt(receipt_path, offset_receipt)
            pipeline.update(phase="failed", error=detail)
            raise
        finally:
            write_receipt(pipeline_path, pipeline)
    return pipeline_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "project-root", "reference", "outputs", "python"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plot-deps", type=Path)
    args = parser.parse_args()
    for name in ("manifest", "project_root", "reference", "outputs", "plot_deps"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())
    args.python = args.python.absolute()
    print(run_e1(args))


if __name__ == "__main__":
    main()
