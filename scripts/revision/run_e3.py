#!/usr/bin/env python3
"""Run the frozen E3 Hopper holdout plan on one verified Colab T4."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from aggregate_e3 import aggregate
from e3_pairing import load_references, verify_preflight
from prepare_e3 import load_plan
from run_e1 import bind_runs
from run_e2 import run_method, verify_runtime
from run_t6_batch import (
    evaluator_environment, gpu_fingerprint, lock_batch, output_path, read_json,
    require_hash, runtime_versions, source_fingerprint, write_receipt,
)


def run_e3(args: argparse.Namespace) -> Path:
    plan, manifest_digest = load_plan(args.manifest, project_root=args.project_root)
    gpu, packages = gpu_fingerprint(), runtime_versions(args.python)
    if gpu["name"] != "Tesla T4" or any(
        any(gpu[key] != value for key, value in reference["gpu"].items())
        or packages != reference["package_versions"]
        for reference in plan["references"]
    ):
        raise ValueError("E3 requires the archived P2a Hopper T4, driver and software")
    references = load_references(plan, args.reference, args.e2_reference)
    identity = {
        "manifest_sha256": manifest_digest, "p2a_plan_sha256": plan["p2a_plan_sha256"],
        "e2_selection_sha256": plan["selection"]["sha256"],
        "source_tree_sha256": source_fingerprint(args.project_root), "gpu": gpu,
        "package_versions": packages,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.project_root, text=True,
        ).strip(),
    }
    preflight, *runs = bind_runs(args, {**plan, "runs": [plan["preflight"], *plan["runs"]]})
    args.outputs.mkdir(parents=True, exist_ok=True)
    receipt_path = output_path(args.outputs, "execution_receipt.json")
    status_path = output_path(args.outputs, "e3_status.json")

    with lock_batch(args.outputs) as lock_fd:
        receipt = read_json(receipt_path) if receipt_path.exists() else {
            "schema_version": 1, "identity": identity, "run_summaries": {},
        }
        if receipt["identity"] != identity:
            raise ValueError("continuing E3 requires the same reviewed inputs and Colab session")
        status = {"schema_version": 1, "identity": identity, "phase": "preflight"}
        write_receipt(status_path, status)
        receipt.pop("error", None)
        receipt.pop("active_run", None)
        previous_preflight = receipt.get("preflight")
        receipt["phase"] = "preflight"
        write_receipt(receipt_path, receipt)
        try:
            env = evaluator_environment(args.outputs, args.project_root)
            preflight_output = output_path(args.outputs, "preflight")
            preflight_output.mkdir(exist_ok=True)
            preflight_args = argparse.Namespace(**(vars(args) | {"outputs": preflight_output}))
            preflight_plan = {
                "scenarios": plan["preflight"]["scenarios"], "eval_episodes": plan["preflight_episodes"],
            }
            replay = {"run_summaries": {}}
            run_method(preflight_args, preflight_plan, preflight, identity, replay, lock_fd, env)
            proof = verify_preflight(
                plan, args.manifest, args.outputs, references,
                source_tree_sha256=identity["source_tree_sha256"],
            )
            observed = replay["run_summaries"][preflight["item"]["run_id"]]
            if (
                proof["status"] != "passed"
                or any(proof[key] is not True for key in (
                    "episode_seeds_equal", "episode_lengths_equal", "returns_bitwise_equal",
                ))
                or proof["summary_sha256"] != observed["summary_sha256"]
                or proof["episodes"] != observed["episodes"]
                or (previous_preflight is not None and proof != previous_preflight)
            ):
                raise ValueError("the verified E3 preflight result changed")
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

            verify_runtime(identity, args.project_root)
            require_hash(args.manifest, manifest_digest)
            for path, checksum in {pair for run in runs for records in run["inputs"].values() for pair in records}:
                require_hash(path, checksum)
            if (
                set(receipt["run_summaries"]) != {item["run_id"] for item in plan["runs"]}
                or sum(row["episodes"] for row in receipt["run_summaries"].values()) != plan["new_episodes"]
            ):
                raise ValueError("the E3 receipt does not cover the full holdout worklist")
            receipt.pop("active_run", None)
            receipt["phase"] = "complete"
            write_receipt(receipt_path, receipt)
        except BaseException as error:
            detail = f"{type(error).__name__}: {error}"
            receipt.update(phase="failed", error=detail)
            status.update(phase="failed", error=detail)
            write_receipt(receipt_path, receipt)
            write_receipt(status_path, status)
            raise

        status.update(phase="aggregating", verified_episodes=plan["new_episodes"])
        write_receipt(status_path, status)
        try:
            aggregate(args.manifest, args.outputs, args.reference, args.e2_reference,
                      output_path(args.outputs, "summary"), project_root=args.project_root)
            status["phase"] = "complete"
        except BaseException as error:
            status.update(phase="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_receipt(status_path, status)
    return receipt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "project-root", "reference", "e2-reference", "outputs", "python"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name in ("manifest", "project_root", "reference", "e2_reference", "outputs"):
        setattr(args, name, getattr(args, name).resolve())
    args.python = args.python.absolute()
    print(run_e3(args))


if __name__ == "__main__":
    main()
