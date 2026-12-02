#!/usr/bin/env python3
"""Collect and summarize the reviewed D-M4′ diagnostic in the E2 T4 session."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from aggregate_dm4prime import load_p2a_references
from prepare_dm4prime import load_plan
from prepare_e2 import load_plan as load_e2_plan
from run_e1 import bind_runs
from run_t6_batch import (
    disable_core_dumps, evaluator_environment, gpu_fingerprint, lock_batch,
    output_path, read_json, require_hash, runtime_versions, sha256,
    source_fingerprint, verify_snapshot, write_receipt,
)


def e2_gate(project_root: Path, receipt_path: Path, identity: dict) -> dict:
    e2_plan, e2_digest = load_e2_plan(
        project_root / "results/revision/E2/plan/manifest.json", project_root=project_root,
    )
    receipt = read_json(receipt_path)
    checked = receipt["identity"]
    shared = ("git_commit", "source_tree_sha256", "gpu", "package_versions", "p2a_plan_sha256")
    preflight = receipt.get("preflight", {})
    reference = next(row for row in e2_plan["references"] if row["seed"] == 101)
    if (
        identity["gpu"]["name"] != "Tesla T4"
        or receipt.get("schema_version") != 1 or receipt["phase"] not in {"running", "complete"}
        or checked["manifest_sha256"] != e2_digest
        or any(checked[key] != identity[key] for key in shared)
        or preflight.get("status") != "passed"
        or preflight.get("training_seed") != e2_plan["preflight"]["seed"]
        or [preflight.get("scenario")] != e2_plan["preflight"]["scenarios"]
        or preflight.get("episodes") != e2_plan["preflight_episodes"]
        or preflight.get("reference_summary_sha256") != reference["summary_sha256"]
        or any(preflight.get(key) is not True for key in (
            "episode_seeds_equal", "episode_lengths_equal", "returns_bitwise_equal",
        ))
    ):
        raise ValueError("D-M4 prime requires the verified E2 preflight in this T4 session")
    return {
        "manifest_sha256": e2_digest,
        "preflight_summary_sha256": preflight["summary_sha256"],
        "reference_summary_sha256": preflight["reference_summary_sha256"],
    }


def verify_run(path: Path, run: dict, identity: dict, episodes: int) -> dict:
    verify_snapshot(path, run, run["inputs"], identity["source_tree_sha256"], "hopper")
    summary_path = output_path(path, "summary.json")
    summary = read_json(summary_path)
    item = run["item"]
    key = item["evaluation_key"]
    privileged = item["method_id"] == "cadr_oracle_age"
    (scenario,) = item["scenarios"]
    result = summary["evaluations"][scenario][key]
    seeds = [run["config"]["eval_seed"] + 100_003 * index for index in range(episodes)]
    if (
        summary["evaluation_methods"] != [key] or set(summary["evaluations"]) != {scenario}
        or summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
        or summary["runtime"]["device"] != identity["gpu"]["name"]
        or summary["runtime"]["torch"] != identity["package_versions"]["torch"]
        or summary["deployment_parameter_updates"] is not False
        or result["method"] != item["evaluator_method"]
        or result["privileged_selected_age"] is not privileged
        or result["episodes"] != episodes or result["episode_seeds"] != seeds
        or len(result["returns"]) != episodes or len(result["episode_lengths"]) != episodes
    ):
        raise ValueError(f"invalid frozen D-M4 prime collection: {item['run_id']}")
    return {"summary_sha256": sha256(summary_path), "episodes": episodes,
            "trace_sha256": sha256(output_path(path, "trace.npz"))}


def collect_run(args, run, identity, episodes, env, lock_fd) -> dict:
    item = run["item"]
    run_id = item["run_id"]
    target = output_path(args.outputs, run_id)
    require_hash(run["config_path"], item["config_sha256"])
    if target.exists():
        return verify_run(target, run, identity, episodes)
    with TemporaryDirectory(prefix=".dm4prime-run-", dir=args.outputs) as tmp:
        stage = Path(tmp) / "run"
        command = [
            str(args.python), "-B", str(args.project_root / "scripts/revision/collect_dm4prime.py"),
            "--config", str(run["config_path"]), "--base-checkpoint", str(run["inputs"]["policy"][0][0]),
            "--dynamics-checkpoint", str(run["inputs"]["dynamics"][0][0]), "--output", str(stage),
        ]
        with output_path(args.outputs, run_id + ".log").open("ab") as log:
            subprocess.run(command, check=True, cwd=args.project_root, env=env, stdout=log,
                           stderr=subprocess.STDOUT, pass_fds=(lock_fd,), preexec_fn=disable_core_dumps)
        record = verify_run(stage, run, identity, episodes)
        stage.replace(target)
    return record


def run_dm4prime(args: argparse.Namespace) -> Path:
    plan, digest = load_plan(args.manifest, project_root=args.project_root)
    load_p2a_references(plan, args.reference)
    identity = {
        "manifest_sha256": digest, "p2a_plan_sha256": plan["p2a_plan_sha256"],
        "source_tree_sha256": source_fingerprint(args.project_root), "gpu": gpu_fingerprint(),
        "package_versions": runtime_versions(args.python),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=args.project_root, text=True,
        ).strip(),
    }
    identity["e2_preflight"] = e2_gate(args.project_root, args.e2_receipt, identity)
    runs = bind_runs(args, plan)
    args.outputs.mkdir(parents=True, exist_ok=True)
    receipt_path = output_path(args.outputs, "execution_receipt.json")
    status_path = output_path(args.outputs, "dm4prime_status.json")
    with lock_batch(args.outputs) as lock_fd:
        receipt = read_json(receipt_path) if receipt_path.exists() else {
            "schema_version": 1, "identity": identity, "run_summaries": {},
        }
        if receipt["identity"] != identity:
            raise ValueError("continuing D-M4 prime requires the same verified inputs and T4 session")
        status = {"schema_version": 1, "identity": identity, "phase": "collecting"}
        write_receipt(status_path, status)
        receipt.pop("error", None)
        receipt["phase"] = "running"
        write_receipt(receipt_path, receipt)
        try:
            env = evaluator_environment(args.outputs, args.project_root)
            for run in runs:
                run_id = run["item"]["run_id"]
                receipt["active_run"] = run_id
                write_receipt(receipt_path, receipt)
                result = collect_run(args, run, identity, plan["eval_episodes"], env, lock_fd)
                previous = receipt["run_summaries"].setdefault(run_id, result)
                if previous != result:
                    raise ValueError(f"previously verified D-M4 prime trace changed: {run_id}")
                write_receipt(receipt_path, receipt)
            if (gpu_fingerprint() != identity["gpu"]
                or source_fingerprint(args.project_root) != identity["source_tree_sha256"]
                or e2_gate(args.project_root, args.e2_receipt, identity) != identity["e2_preflight"]):
                raise ValueError("D-M4 prime collection runtime, source or preflight changed")
            require_hash(args.manifest, digest)
            for path, checksum in {pair for run in runs for records in run["inputs"].values() for pair in records}:
                require_hash(path, checksum)
            if sum(row["episodes"] for row in receipt["run_summaries"].values()) != plan["new_episodes"]:
                raise ValueError("the D-M4 prime collection receipt is incomplete")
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
            result = output_path(args.outputs, "summary")
            command = [str(args.python), "-B", str(args.project_root / "scripts/revision/aggregate_dm4prime.py"),
                       "--manifest", str(args.manifest), "--outputs", str(args.outputs), "--output", str(result),
                       "--reference", str(args.reference), "--project-root", str(args.project_root), "--device", "cuda"]
            subprocess.run(command, check=True, env=env, cwd=args.project_root, pass_fds=(lock_fd,))
            status["phase"] = "complete"
        except BaseException as error:
            status.update(phase="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_receipt(status_path, status)
    return receipt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "project-root", "outputs", "e2-receipt", "reference", "python"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name in ("manifest", "project_root", "outputs", "e2_receipt", "reference"):
        setattr(args, name, getattr(args, name).resolve())
    args.python = args.python.absolute()
    print(run_dm4prime(args))


if __name__ == "__main__":
    main()
