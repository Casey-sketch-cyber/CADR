#!/usr/bin/env python3
"""Run the reviewed E2 Hopper grid and archive its deterministic selection."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from aggregate_e2 import aggregate, load_references, verify_preflight
from prepare_e2 import REFERENCE_METHOD, load_plan
from run_e1 import bind_runs
from run_t6_batch import (
    disable_core_dumps, evaluator_environment, gpu_fingerprint, lock_batch,
    output_path, read_json, require_hash, runtime_versions, sha256, source_fingerprint,
    verify_snapshot, verify_summary, write_receipt,
)


def verify_runtime(identity: dict, project_root: Path) -> None:
    if (gpu_fingerprint() != identity["gpu"]
        or source_fingerprint(project_root) != identity["source_tree_sha256"]):
        raise RuntimeError("E2 GPU or package source changed during evaluation")


def run_method(
    args: argparse.Namespace, plan: dict, run: dict, identity: dict,
    receipt: dict, lock_fd: int, env: dict,
) -> None:
    item = run["item"]
    run_id = item["run_id"]
    path = output_path(args.outputs, run_id)
    summary_path = output_path(path, "summary.json")
    tree = identity["source_tree_sha256"]
    verify_runtime(identity, args.project_root)
    require_hash(run["config_path"], item["config_sha256"])
    if path.exists():
        verify_snapshot(path, run, run["inputs"], tree, "hopper")

    if not summary_path.is_file():
        command = [
            str(args.python), "-B", "-m", "dt_corl_delay.evaluate_checkpoints",
            "--config", str(run["config_path"]),
            "--base-checkpoint", str(run["inputs"]["policy"][0][0]),
            "--dynamics-checkpoint", str(run["inputs"]["dynamics"][0][0]),
            "--output", str(path),
        ]
        if path.exists():
            command.append("--resume")
        with output_path(args.outputs, run_id + ".log").open("ab") as log:
            subprocess.run(
                command, cwd=args.project_root, env=env, stdout=log,
                stderr=subprocess.STDOUT, check=True, pass_fds=(lock_fd,),
                preexec_fn=disable_core_dumps,
            )

    verify_snapshot(path, run, run["inputs"], tree, "hopper")
    if item["method_id"] != REFERENCE_METHOD:
        # The grid has the complete T6 scenario set. The fixed-delay-only
        # preflight instead receives its own paired archive verification below.
        verify_summary(path, run, {**plan, "task": "hopper"}, tree)
    document = read_json(summary_path)
    if (
        document["information_boundary"] != "delayed_observation_and_revealed_acks_only"
        or document["runtime"]["device"] != identity["gpu"]["name"]
        or document["runtime"]["torch"] != identity["package_versions"]["torch"]
        or any(s[item["evaluation_key"]]["method"] != item["evaluator_method"]
               for s in document["evaluations"].values())
    ):
        raise ValueError(f"invalid E2 method, information boundary or runtime: {run_id}")

    record = {"summary_sha256": sha256(summary_path),
              "episodes": len(plan["scenarios"]) * plan["eval_episodes"]}
    previous = receipt["run_summaries"].get(run_id)
    if previous is not None and previous != record:
        raise ValueError(f"previously verified E2 summary changed: {run_id}")
    receipt["run_summaries"][run_id] = record


def run_e2(args: argparse.Namespace) -> Path:
    plan, manifest_digest = load_plan(args.manifest, project_root=args.project_root)
    references = load_references(args.reference)
    gpu, packages = gpu_fingerprint(), runtime_versions(args.python)
    if any(
        gpu["name"] != "Tesla T4"
        or any(gpu[key] != value for key, value in reference["gpu"].items())
        or packages != reference["package_versions"]
        for reference in references.values()
    ):
        raise ValueError("E2 requires the archived P2a Hopper T4 class, driver and software")

    identity = {
        "manifest_sha256": manifest_digest,
        "source_tree_sha256": source_fingerprint(args.project_root),
        "p2a_plan_sha256": plan["p2a_plan_sha256"],
        "gpu": gpu,
        "package_versions": packages,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.project_root, text=True,
        ).strip(),
    }
    preflight, *runs = bind_runs(args, {**plan, "runs": [plan["preflight"], *plan["runs"]]})
    args.outputs.mkdir(parents=True, exist_ok=True)
    receipt_path = output_path(args.outputs, "execution_receipt.json")
    status_path = output_path(args.outputs, "e2_status.json")
    with lock_batch(args.outputs) as lock_fd:
        receipt = read_json(receipt_path) if receipt_path.exists() else {
            "schema_version": 1, "identity": identity, "run_summaries": {},
        }
        if receipt["identity"] != identity:
            raise ValueError("continuing E2 requires the same reviewed inputs and Colab session")
        status = {"schema_version": 1, "identity": identity, "phase": "preflight"}
        write_receipt(status_path, status)
        receipt.pop("error", None)
        previous_preflight = receipt.get("preflight")
        receipt.pop("active_run", None)
        receipt["phase"] = "preflight"
        write_receipt(receipt_path, receipt)
        try:
            env = evaluator_environment(args.outputs, args.project_root)
            preflight_output = output_path(args.outputs, "preflight")
            preflight_output.mkdir(exist_ok=True)
            preflight_args = argparse.Namespace(**(vars(args) | {"outputs": preflight_output}))
            preflight_plan = {"scenarios": preflight["item"]["scenarios"],
                              "eval_episodes": plan["preflight_episodes"]}
            preflight_receipt = {"run_summaries": {}}
            run_method(preflight_args, preflight_plan, preflight, identity, preflight_receipt, lock_fd, env)
            proof = verify_preflight(
                plan, args.manifest, args.outputs, references,
                source_tree_sha256=identity["source_tree_sha256"],
            )
            candidate = preflight_receipt["run_summaries"][preflight["item"]["run_id"]]
            if (proof["status"] != "passed" or proof["returns_bitwise_equal"] is not True
                or proof["summary_sha256"] != candidate["summary_sha256"]
                or proof["episodes"] != candidate["episodes"]
                or (previous_preflight is not None and proof != previous_preflight)):
                raise ValueError("the verified E2 preflight result changed")
            verify_runtime(identity, args.project_root)
            receipt.update(phase="running", preflight=proof)
            write_receipt(receipt_path, receipt)
            status.update(phase="evaluating", verified_preflight_episodes=proof["episodes"])
            write_receipt(status_path, status)
            for run in runs:
                receipt["active_run"] = run["item"]["run_id"]
                write_receipt(receipt_path, receipt)
                run_method(args, plan, run, identity, receipt, lock_fd, env)
                write_receipt(receipt_path, receipt)
            require_hash(args.manifest, manifest_digest)
            for path, digest in {pair for run in runs for records in run["inputs"].values() for pair in records}:
                require_hash(path, digest)
            verify_runtime(identity, args.project_root)
            if sum(row["episodes"] for row in receipt["run_summaries"].values()) != plan["new_episodes"]:
                raise ValueError("the E2 receipt does not cover the full selection grid")
            receipt.pop("active_run", None)
            receipt["phase"] = "complete"
            write_receipt(receipt_path, receipt)
        except BaseException as error:
            detail = f"{type(error).__name__}: {error}"
            receipt.update(phase="failed", error=detail)
            write_receipt(receipt_path, receipt)
            status.update(phase="failed", error=detail)
            write_receipt(status_path, status)
            raise
        status.update(phase="aggregating", verified_episodes=plan["new_episodes"])
        write_receipt(status_path, status)
        try:
            aggregate(args.manifest, args.outputs, args.reference, output_path(args.outputs, "summary"))
            status["phase"] = "complete"
        except BaseException as error:
            status.update(phase="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_receipt(status_path, status)
    return receipt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "project-root", "reference", "outputs", "python"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name in ("manifest", "project_root", "reference", "outputs"):
        setattr(args, name, getattr(args, name).resolve())
    args.python = args.python.absolute()
    print(run_e2(args))


if __name__ == "__main__":
    main()
