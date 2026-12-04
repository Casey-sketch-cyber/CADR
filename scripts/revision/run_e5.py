#!/usr/bin/env python3
"""Run the reviewed Hopper E5 trace worklist after both T4 preflights."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess

from aggregate_e5 import aggregate
from aggregate_p2b1 import GPU_FIELDS
from aggregate_t6 import relative_file
from audit_e5_traces import audit_content, checked_trace
from e5_pairing import (
    archive_runtime, hardware_reference, match_episodes, trace_digests, verified_unit, verify_hardware_gate,
    verify_task_gate,
)
from prepare_e5 import REFERENCE_METHOD, SEEDS, TRACE_ROOT, load_plan
from run_e1 import bind_runs
from run_e2 import verify_runtime
from run_t6_batch import (
    disable_core_dumps, evaluator_environment, gpu_fingerprint, lock_batch, output_path, read_json,
    require_hash, runtime_versions, source_fingerprint, verify_snapshot, write_receipt,
)


def verified_audit(plan: dict, project_root: Path) -> str:
    path = relative_file(project_root, plan["audit"])
    reviewed = subprocess.check_output(["git", "show", f"HEAD:{plan['audit']}"], cwd=project_root)
    if path.read_bytes() != reviewed or audit_content(plan, project_root / TRACE_ROOT) != reviewed:
        raise ValueError("E5 requires the reviewed, reproducible CPU trace audit")
    return sha256(reviewed).hexdigest()


def evaluate(args: argparse.Namespace, run: dict, output: Path, identity: dict, runtime: dict, lock_fd: int, env: dict):
    item = run["item"]
    run_id = item["run_id"]
    directory = output_path(output, run_id)
    tree = identity["source_tree_sha256"]
    verify_runtime(identity, args.project_root)
    require_hash(run["config_path"], item["config_sha256"])
    if directory.exists():
        verify_snapshot(directory, run, run["inputs"], tree, "hopper")
    summary = output_path(directory, "summary.json")
    if not summary.is_file():
        command = [
            str(args.python), "-B", "-m", "dt_corl_delay.evaluate_checkpoints",
            "--config", str(run["config_path"]),
            "--base-checkpoint", str(run["inputs"]["policy"][0][0]),
            "--dynamics-checkpoint", str(run["inputs"]["dynamics"][0][0]),
            "--output", str(directory),
        ]
        if directory.exists():
            command.append("--resume")
        with output_path(output, run_id + ".log").open("ab") as stream:
            subprocess.run(command, cwd=args.project_root, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           check=True, pass_fds=(lock_fd,), preexec_fn=disable_core_dumps)
    verify_snapshot(directory, run, run["inputs"], tree, "hopper")
    return verified_unit(output, args.manifest.parent, item, identity, runtime)


def runner_identity(plan: dict, manifest_sha256: str, args: argparse.Namespace) -> dict:
    gpu, packages = gpu_fingerprint(), runtime_versions(args.python)
    reference = plan["hardware_reference"]
    if (
        gpu["name"] != "Tesla T4" or {key: gpu[key] for key in GPU_FIELDS} != reference["gpu"]
        or packages != reference["package_versions"]
    ):
        raise ValueError("E5 requires the archived P2a Hopper Tesla T4, driver and software")
    return {
        "manifest_sha256": manifest_sha256, "p2a_plan_sha256": plan["p2a_plan_sha256"],
        "selection_sha256": plan["selection"]["sha256"], "source_tree_sha256": source_fingerprint(args.project_root),
        "trace_audit_sha256": verified_audit(plan, args.project_root), "trace_sha256": trace_digests(plan),
        "gpu": gpu, "package_versions": packages,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=args.project_root, text=True).strip(),
    }


def run_e5(args: argparse.Namespace) -> Path:
    plan, digest = load_plan(args.manifest, args.project_root)
    identity = runner_identity(plan, digest, args)
    archive = hardware_reference(plan, args.reference)
    runtime = archive_runtime(archive)
    hardware, first, second, *runs = bind_runs(args, {
        **plan, "runs": [plan["hardware_preflight"], *plan["task_preflights"], *plan["runs"]],
    })
    args.outputs.mkdir(parents=True, exist_ok=True)
    receipt_path = output_path(args.outputs, "execution_receipt.json")
    status_path = output_path(args.outputs, "e5_status.json")
    with lock_batch(args.outputs) as lock_fd:
        receipt = read_json(receipt_path) if receipt_path.exists() else {
            "schema_version": 1, "identity": identity, "run_summaries": {},
        }
        if receipt["identity"] != identity:
            raise ValueError("continuing E5 requires the same reviewed trace manifest and T4 session")
        phases = ("hardware_preflight", "task_preflight")
        if receipt.get("phase") == "failed" and receipt.get("failed_phase") in phases:
            raise ValueError("an E5 preflight failed; preserve the receipt for review")
        receipt.pop("active_run", None)
        receipt.pop("error", None)
        receipt.pop("failed_phase", None)
        status = {"schema_version": 1, "identity": identity}

        def phase(name: str) -> None:
            receipt["phase"] = status["phase"] = name
            write_receipt(receipt_path, receipt)
            write_receipt(status_path, status)

        try:
            env = evaluator_environment(args.outputs, args.project_root)
            phase("hardware_preflight")
            preflight = output_path(args.outputs, "preflight")
            preflight.mkdir(exist_ok=True)
            observed, _ = evaluate(args, hardware, preflight, identity, runtime, lock_fd, env)
            hardware_proof = verify_hardware_gate(plan, args.manifest, args.outputs, archive, identity["source_tree_sha256"])
            if any(hardware_proof[key] != value for key, value in observed.items()):
                raise ValueError("E5 hardware preflight snapshot changed")
            if receipt.get("hardware_preflight", hardware_proof) != hardware_proof:
                raise ValueError("E5 hardware preflight does not match the prior verified receipt")
            receipt["hardware_preflight"] = hardware_proof
            status["verified_hardware_preflight_episodes"] = hardware_proof["episodes"]

            phase("task_preflight")
            preflight = output_path(args.outputs, "task_preflight")
            preflight.mkdir(exist_ok=True)
            observed = {run["item"]["run_id"]: evaluate(args, run, preflight, identity, runtime, lock_fd, env)[0]
                        for run in (first, second)}
            task_proof, repeat = verify_task_gate(plan, args.manifest.parent, args.outputs, identity, runtime)
            if task_proof["replays"] != observed or receipt.get("task_preflight", task_proof) != task_proof:
                raise ValueError("E5 task preflight does not match the prior verified receipt")
            receipt["task_preflight"] = task_proof
            status["verified_task_preflight_episodes_each"] = task_proof["episodes_each"]

            phase("running")
            for run in runs:
                item = run["item"]
                run_id = item["run_id"]
                receipt["active_run"] = run_id
                write_receipt(receipt_path, receipt)
                record, rows = evaluate(args, run, args.outputs, identity, runtime, lock_fd, env)
                if item["method_id"] == REFERENCE_METHOD and item["seed"] == SEEDS[0]:
                    match_episodes(rows[task_proof["scenario"]], repeat, task_proof["episodes_each"])
                if receipt["run_summaries"].get(run_id, record) != record:
                    raise ValueError(f"completed E5 run changed: {run_id}")
                receipt["run_summaries"][run_id] = record
                write_receipt(receipt_path, receipt)

            verify_runtime(identity, args.project_root)
            require_hash(args.manifest, digest)
            require_hash(relative_file(args.project_root, plan["audit"]), identity["trace_audit_sha256"])
            for pin in plan["traces"]:
                checked_trace(args.project_root / TRACE_ROOT, pin)
            for path, checksum in {entry for run in runs for inputs in run["inputs"].values() for entry in inputs}:
                require_hash(path, checksum)
            if (
                set(receipt["run_summaries"]) != {item["run_id"] for item in plan["runs"]}
                or sum(row["episodes"] for row in receipt["run_summaries"].values()) != plan["new_episodes"]
            ):
                raise ValueError("E5 execution does not cover the full trace worklist")
            receipt.pop("active_run", None)
            receipt["phase"] = "complete"
            write_receipt(receipt_path, receipt)
        except BaseException as error:
            detail = f"{type(error).__name__}: {error}"
            receipt.update(phase="failed", failed_phase=status.get("phase"), error=detail)
            status.update(phase="failed", error=detail)
            write_receipt(receipt_path, receipt)
            write_receipt(status_path, status)
            raise

        status.update(phase="aggregating", verified_episodes=plan["new_episodes"])
        write_receipt(status_path, status)
        try:
            aggregate(args.manifest, args.outputs, args.reference, output_path(args.outputs, "summary"),
                      project_root=args.project_root)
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
    print(run_e5(args))


if __name__ == "__main__":
    main()
