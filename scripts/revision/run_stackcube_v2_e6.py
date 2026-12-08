"""Run StackCube E6 calibration on the reviewed ManiSkill T4 profile."""

from __future__ import annotations

import argparse
from math import isfinite
from pathlib import Path
import subprocess

from aggregate_e6 import offset_counts
from aggregate_t6 import load_json
from prepare_stackcube_v2_e6 import OFFSET_METHOD, OFFSET_START, ROOT, SESSION, STAGE, load_plan, plan_items
from run_e4 import (
    GPU_FIELDS, bind_inputs, frozen_runtime, git_commit, record_run, results, save_run, verified_config,
    verify_hardware, verify_repeats, verify_snapshot,
)
from run_t6_batch import (
    disable_core_dumps, evaluator_command, evaluator_environment, gpu_fingerprint, lock_batch,
    output_path, read_json, runtime_versions, source_fingerprint, write_receipt,
)


OFFSET_BOUNDARY = "privileged_selected_age_evaluation_only"


def official_source(maniskill_root: Path) -> dict:
    from dt_corl_delay.maniskill_diffusion import official_maniskill_source_provenance

    return official_maniskill_source_provenance(maniskill_root)


def verify_profile(plan: dict, identity: dict) -> None:
    reference = plan["hardware_gates"][SESSION]["reference"]
    if (
        {key: identity["gpu"][key] for key in GPU_FIELDS} != reference["gpu"]
        or identity["package_versions"] != reference["package_versions"]
    ):
        raise ValueError("StackCube E6 requires the pinned P2a ManiSkill Colab T4 and package versions")


def verify_row(row: dict, item: dict, scene: str) -> None:
    count = item["eval_episodes"]
    seeds = [item["eval_seed"] + 100_003 * index for index in range(count)]
    lengths, scores = row["episode_lengths"], row["returns"]
    if (
        row["method"] != OFFSET_METHOD or row["scenario"] != scene or row["privileged_selected_age"] is not True
        or row["episodes"] != count or row["episode_seeds"] != seeds
        or any(type(seed) is not int for seed in row["episode_seeds"])
        or len(lengths) != count or any(type(length) is not int or length <= 0 for length in lengths)
        or len(scores) != count or any(type(value) not in (int, float) or not isfinite(value) for value in scores)
        or row.get("controller_timing") is not None
    ):
        raise ValueError(f"Invalid StackCube E6 paired episodes: {item['run_id']}/{scene}")
    flags = row["episode_success_steps"]
    occupancies, once, end = (row[key] for key in ("success_occupancies", "successes", "successes_at_end"))
    if any(len(values) != count for values in (flags, occupancies, once, end)):
        raise ValueError(f"Incomplete StackCube E6 success records: {item['run_id']}/{scene}")
    for steps, length, occupancy, success, at_end in zip(flags, lengths, occupancies, once, end, strict=True):
        if (
            len(steps) != length or any(type(step) is not bool for step in steps)
            or any(type(value) not in (int, float) for value in (occupancy, success, at_end))
            or (occupancy, success, at_end) != (sum(steps) / length, float(any(steps)), float(steps[-1]))
        ):
            raise ValueError(f"StackCube E6 success metrics differ from step records: {item['run_id']}/{scene}")
    counts = offset_counts(row, item["offset"])
    # The synthetic reset observation does not open the gate. The first physical
    # packet is generated after decision 0 and arrives at zero-based delay + 1.
    first_arrival = {"fixed_delay_2": 3, "fixed_delay_4": 5}[scene]
    if counts["offset_gated_off_steps"] != sum(min(length, first_arrival) for length in lengths):
        raise ValueError(f"StackCube E6 first-arrival gating differs: {item['run_id']}/{scene}")


def verified_rows(summary: dict, item: dict, identity: dict) -> dict:
    if "offset" not in item:
        return results(summary, item, identity)
    runtime = summary["runtime"]
    if (
        summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
        or summary.get("deployment_parameter_updates") is not False
        or summary["information_boundary"] != OFFSET_BOUNDARY
        or summary["evaluation_methods"] != [OFFSET_METHOD]
        or summary.get("included_privileged_cadr_oracle_age_offset") is not True
        or type(summary.get("oracle_age_offset")) is not int or summary["oracle_age_offset"] != item["offset"]
        or summary.get("oracle_age_offset_start") != OFFSET_START
        or runtime != {"device": identity["gpu"]["name"], "torch": identity["package_versions"]["torch"],
                       "cuda": "12.8"}
        or summary["dynamics_training_summary"]["step"] != 20_000
        or set(summary["evaluations"]) != set(item["scenarios"])
    ):
        raise ValueError(f"Invalid StackCube E6 offset run provenance: {item['run_id']}")
    rows = {}
    for scene in item["scenarios"]:
        chunk = summary["evaluations"][scene]
        if OFFSET_METHOD not in chunk or set(chunk) - {OFFSET_METHOD, "wall_seconds"}:
            raise ValueError(f"Unexpected StackCube E6 methods: {item['run_id']}/{scene}")
        row = chunk[OFFSET_METHOD]
        verify_row(row, item, scene)
        rows[scene] = row
    return rows


def checked_result(directory: Path, item: dict, config: dict, identity: dict, *, inputs=None, digest=None):
    verify_snapshot(directory, item, config, identity, inputs)
    snapshot = read_json(output_path(directory, "inputs.json"))
    if snapshot["official_maniskill_source"] != identity["official_maniskill_source"]:
        raise ValueError(f"StackCube E6 official ManiSkill source differs: {item['run_id']}")
    summary, proof = load_json(output_path(directory, "summary.json"), digest)
    return verified_rows(summary, item, identity), proof


def evaluate(args, item, identity, section, inputs, lock_fd, env):
    config_path, config = verified_config(args.manifest.parent, item)
    run_id = item["run_id"]
    directory = output_path(section, run_id)
    if directory.exists():
        raise ValueError(f"Existing StackCube E6 evaluation requires inspection: {run_id}")
    frozen_runtime(args, identity)
    cmd = evaluator_command(argparse.Namespace(task=item["task"], python=args.python,
                                               maniskill_root=args.maniskill_root),
                            {"config_path": config_path}, inputs, directory)
    with output_path(section, run_id + ".log").open("xb") as log:
        subprocess.run(cmd, cwd=args.project_root, env=env, check=True, stdout=log,
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=(lock_fd,),
                       preexec_fn=disable_core_dumps)
    return checked_result(directory, item, config, identity, inputs=inputs)


def run_calibration(args: argparse.Namespace) -> Path:
    plan, digest = load_plan(args.manifest, args.project_root)
    identity = {
        "session": SESSION, "manifest_sha256": digest, "retrain_lock_sha256": plan["retrain_lock_sha256"],
        "git_commit": git_commit(args.project_root), "source_tree_sha256": source_fingerprint(args.project_root),
        "gpu": gpu_fingerprint(), "package_versions": runtime_versions(args.python),
        "official_maniskill_source": official_source(args.maniskill_root),
    }
    verify_profile(plan, identity)
    inputs = bind_inputs(args.project_root, plan_items(plan))
    root = args.outputs
    root.mkdir(parents=True, exist_ok=True)
    path = output_path(root, "execution_receipt.json")
    receipt = {"schema_version": 1, "stage": STAGE, "identity": identity, "runs": {}}

    with lock_batch(root) as lock_fd:
        if path.exists():
            raise ValueError("Existing StackCube E6 receipt requires inspection before another launch")
        try:
            env = evaluator_environment(root, args.project_root)

            def run(item, section):
                directory = output_path(root, section)
                directory.mkdir(exist_ok=True)
                base_id = item["run_id"].split("_repeat_")[0]
                return evaluate(args, item, identity, directory, inputs[base_id], lock_fd, env)

            def phase(name):
                receipt["phase"] = name
                write_receipt(path, receipt)

            phase("hardware_preflight")
            receipt["hardware_preflight"] = verify_hardware(run, plan, SESSION, args.manifest, args.reference)
            phase("task_preflight")
            receipt["task_preflights"] = verify_repeats(run, plan, SESSION)
            phase("evaluating")
            for item in plan["runs"]:
                record_run(path, receipt, item)
                _, checksum = run(item, "formal")
                save_run(receipt, item, checksum)
                write_receipt(path, receipt)

            if sum(item["episodes"] for item in receipt["runs"].values()) != plan["new_episodes"]:
                raise ValueError("StackCube E6 calibration coverage differs from the approved plan")
            frozen_runtime(args, identity)
            if official_source(args.maniskill_root) != identity["official_maniskill_source"]:
                raise ValueError("Official ManiSkill source changed during StackCube E6 calibration")
            if load_plan(args.manifest, args.project_root)[1] != digest:
                raise ValueError("StackCube E6 calibration plan changed during evaluation")
            bind_inputs(args.project_root, plan_items(plan))
            receipt.pop("active_run", None)
            receipt["phase"] = "complete"
        except BaseException as error:
            receipt.update(phase="failed", failed_phase=receipt.get("phase"), error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_receipt(path, receipt)
    return path


def verify_session(manifest: Path, project_root: Path, reference: Path, outputs: Path) -> tuple[dict, dict, dict]:
    plan, digest = load_plan(manifest, project_root)
    receipt, receipt_digest = load_json(output_path(outputs, "execution_receipt.json"))
    identity = receipt["identity"]
    if (
        receipt["schema_version"] != 1 or receipt["stage"] != STAGE or receipt["phase"] != "complete"
        or identity["session"] != SESSION or identity["manifest_sha256"] != digest
        or identity["git_commit"] != git_commit(project_root)
        or identity["source_tree_sha256"] != source_fingerprint(project_root)
        or identity["retrain_lock_sha256"] != plan["retrain_lock_sha256"]
        or set(receipt["runs"]) != {item["run_id"] for item in plan["runs"]}
    ):
        raise ValueError("StackCube E6 receipt is incomplete or differs from the reviewed checkout and worklist")
    verify_profile(plan, identity)

    def load(item, section, expected_hash=None):
        _, config = verified_config(manifest.parent, item)
        directory = output_path(output_path(outputs, section), item["run_id"])
        return checked_result(directory, item, config, identity, digest=expected_hash)

    if verify_hardware(load, plan, SESSION, manifest, reference) != receipt["hardware_preflight"]:
        raise ValueError("StackCube E6 hardware preflight differs from its receipt")
    if verify_repeats(load, plan, SESSION) != receipt["task_preflights"]:
        raise ValueError("StackCube E6 task preflight differs from its receipt")
    outcomes = {}
    for item in plan["runs"]:
        row = receipt["runs"][item["run_id"]]
        if row["episodes"] != item["eval_episodes"] * len(item["scenarios"]):
            raise ValueError(f"Incorrect StackCube E6 episode count: {item['run_id']}")
        rows, _ = load(item, "formal", row["summary_sha256"])
        for scene, metrics in rows.items():
            key = (item["seed"], item["offset"], scene)
            if key in outcomes:
                raise ValueError(f"Duplicate StackCube E6 calibration cell: {key}")
            outcomes[key] = metrics
    if sum(row["episodes"] for row in outcomes.values()) != plan["new_episodes"]:
        raise ValueError("StackCube E6 verified episode count differs from the worklist")

    evidence = {
        "manifest_sha256": digest, "execution_receipt_sha256": receipt_digest,
        "retrain_lock_sha256": identity["retrain_lock_sha256"],
        "git_commit": identity["git_commit"], "source_tree_sha256": identity["source_tree_sha256"],
        "gpu": {key: identity["gpu"][key] for key in GPU_FIELDS}, "package_versions": identity["package_versions"],
        "official_maniskill_source": identity["official_maniskill_source"],
        "hardware_preflight": receipt["hardware_preflight"], "task_preflights": receipt["task_preflights"],
    }
    return plan, outcomes, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "reference", "outputs", "python", "maniskill-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    for name in ("manifest", "project_root", "reference", "outputs", "maniskill_root"):
        setattr(args, name, getattr(args, name).resolve())
    args.python = args.python.absolute()
    print(run_calibration(args))


if __name__ == "__main__":
    main()
