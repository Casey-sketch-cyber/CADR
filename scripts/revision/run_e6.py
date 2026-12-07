"""Run the gated E6 worklist and verify a complete private result archive."""

from __future__ import annotations

import argparse
from math import isfinite
from pathlib import Path
import subprocess

from aggregate_e6 import offset_counts
from aggregate_t6 import load_json
from prepare_e6 import (
    CLEAN, CALIBRATED_QUANTILE, OFFSET_METHOD, OFFSET_START, ROOT, load_plan, plan_items,
)
from run_e4 import (
    GPU_FIELDS, bind_inputs, clean_checks, frozen_runtime, git_commit, record_run, results, save_run,
    verified_config, verify_hardware, verify_repeats, verify_snapshot,
)
from run_t6_batch import (
    disable_core_dumps, evaluator_command, evaluator_environment, gpu_fingerprint, lock_batch,
    output_path, require_hash, runtime_versions, source_fingerprint, write_receipt,
)


SESSION = "iql"
OFFSET_BOUNDARY = "privileged_selected_age_evaluation_only"


def verify_runtime_profile(plan: dict, identity: dict) -> None:
    reference = plan["hardware_gates"][SESSION]["reference"]
    if (
        {key: identity["gpu"][key] for key in GPU_FIELDS} != reference["gpu"]
        or identity["package_versions"] != reference["package_versions"]
    ):
        raise ValueError("E6 requires the pinned P2a Colab Tesla T4 and package versions")
    if plan["phase"] == "holdout":
        if identity["source_tree_sha256"] != plan["calibration_lock"]["source_tree_sha256"]:
            raise ValueError("E6 holdout must use the same evaluated source tree as reviewed calibration")


def verified_results(summary: dict, item: dict, identity: dict) -> dict:
    if "offset" not in item:
        return results(summary, item, identity)
    offset = item["offset"]
    runtime = {
        "device": identity["gpu"]["name"], "torch": identity["package_versions"]["torch"],
        "cuda": "12.8", "dynamics_rollout_dtype": "float32",
    }
    if (
        summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
        or summary["deployment_parameter_updates"] is not False
        or summary["information_boundary"] != OFFSET_BOUNDARY
        or summary["evaluation_methods"] != [OFFSET_METHOD]
        or summary.get("included_privileged_cadr_oracle_age_offset") is not True
        or type(summary.get("oracle_age_offset")) is not int or summary["oracle_age_offset"] != offset
        or summary.get("oracle_age_offset_start") != OFFSET_START
        or summary["runtime"] != runtime or set(summary["evaluations"]) != set(item["scenarios"])
    ):
        raise ValueError(f"Invalid E6 offset run provenance: {item['run_id']}")
    count = item["eval_episodes"]
    seeds = [item["eval_seed"] + 100_003 * index for index in range(count)]
    outcomes = {}
    for scene in item["scenarios"]:
        chunk = summary["evaluations"][scene]
        row = chunk[OFFSET_METHOD]
        lengths, scores = row["episode_lengths"], row["returns"]
        if (
            set(chunk) - {OFFSET_METHOD, "wall_seconds"} or row["method"] != OFFSET_METHOD
            or row["scenario"] != scene or row["privileged_selected_age"] is not True
            or row["episodes"] != count or row["episode_seeds"] != seeds
            or any(type(seed) is not int for seed in row["episode_seeds"])
            or len(lengths) != count or any(type(length) is not int or length <= 0 for length in lengths)
            or len(scores) != count or any(type(value) not in (int, float) or not isfinite(value) for value in scores)
            or row.get("controller_timing") is not None
        ):
            raise ValueError(f"Invalid E6 offset episode rows: {item['run_id']}/{scene}")
        offset_counts(row, offset)
        outcomes[scene] = row
    return outcomes


def read_result(directory: Path, item: dict, config: dict, identity: dict,
                *, resolved_inputs=None, expected_hash: str | None = None) -> tuple[dict, str]:
    verify_snapshot(directory, item, config, identity, resolved_inputs)
    result, digest = load_json(output_path(directory, "summary.json"), expected_hash)
    return verified_results(result, item, identity), digest


def evaluate(args, item, identity, section, resolved_inputs, lock_fd, env):
    config_path, config = verified_config(args.manifest.parent, item)
    run_id = item["run_id"]
    directory = output_path(section, run_id)
    if directory.exists():
        raise ValueError(f"Previous E6 evaluation requires inspection: {run_id}")
    frozen_runtime(args, identity)
    command = evaluator_command(argparse.Namespace(task="hopper", python=args.python),
                                {"config_path": config_path}, resolved_inputs, directory)
    with output_path(section, run_id + ".log").open("xb") as log:
        subprocess.run(command, cwd=args.project_root, env=env, check=True, stdout=log,
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=(lock_fd,),
                       preexec_fn=disable_core_dumps)
    return read_result(directory, item, config, identity, resolved_inputs=resolved_inputs)


def frozen_pins(plan: dict) -> list[dict]:
    pins = {pin["path"]: pin for item in plan_items(plan) for pin in item["inputs"]}
    return [pins[path] for path in sorted(pins)]


def clean_flags(plan: dict, outcomes: dict) -> dict:
    if plan["phase"] == "calibration":
        return {}
    checks = {}
    for task, settings in plan["tasks"].items():
        calibrated = plan["upper_quantile_aliases"].get(task, CALIBRATED_QUANTILE)
        for seed in plan["seeds"]:
            pair = {
                "direct": outcomes[task, seed, "direct", CLEAN],
                "upper_quantile": outcomes[task, seed, calibrated, CLEAN],
            }
            checks[f"{task}:{seed}"] = clean_checks(pair, settings["eval_episodes"], False, task, seed)
    return checks


def add_outcomes(outcomes: dict, item: dict, rows: dict) -> None:
    for scene, row in rows.items():
        key = (item["task"], item["seed"], item["method_id"], scene)
        if key in outcomes:
            raise ValueError(f"Duplicate E6 evaluation cell: {key}")
        outcomes[key] = row


def run_session(args: argparse.Namespace) -> Path:
    plan, digest = load_plan(args.manifest, args.project_root, calibration_lock=args.calibration_lock)
    phase = plan["phase"]
    gpu, packages = gpu_fingerprint(), runtime_versions(args.python)
    identity = {
        "session": SESSION, "phase": phase, "manifest_sha256": digest,
        "git_commit": git_commit(args.project_root), "source_tree_sha256": source_fingerprint(args.project_root),
        "gpu": gpu, "package_versions": packages,
    }
    verify_runtime_profile(plan, identity)
    inputs = bind_inputs(args.project_root, plan_items(plan))
    root = output_path(args.outputs, phase)
    root.mkdir(parents=True, exist_ok=True)
    path = output_path(root, "execution_receipt.json")
    receipt = {
        "schema_version": 1, "stage": "e6", "identity": identity, "runs": {}, "clean_checks": {},
        "frozen_inputs": frozen_pins(plan),
    }

    with lock_batch(root) as lock_fd:
        if path.exists():
            raise ValueError("Existing E6 receipt requires inspection before another launch")
        try:
            env = evaluator_environment(root, args.project_root)

            def run(item, section):
                directory = output_path(root, section)
                directory.mkdir(exist_ok=True)
                base_id = item["run_id"].split("_repeat_")[0]
                return evaluate(args, item, identity, directory, inputs[base_id], lock_fd, env)

            def set_phase(name):
                receipt["phase"] = name
                write_receipt(path, receipt)

            set_phase("hardware_preflight")
            receipt["hardware_preflight"] = verify_hardware(run, plan, SESSION, args.manifest, args.reference)
            set_phase("task_preflight")
            receipt["task_preflights"] = verify_repeats(run, plan, SESSION)
            outcomes = {}

            def run_items(items):
                for item in items:
                    record_run(path, receipt, item)
                    rows, checksum = run(item, "formal")
                    add_outcomes(outcomes, item, rows)
                    save_run(receipt, item, checksum)
                    write_receipt(path, receipt)

            if phase == "holdout":
                set_phase("clean_f3")
                run_items(item for item in plan["runs"] if item["scenarios"] == [CLEAN])
                receipt["clean_checks"] = clean_flags(plan, outcomes)
            set_phase("evaluating")
            run_items(item for item in plan["runs"] if item["scenarios"] != [CLEAN])
            if sum(row["episodes"] for row in outcomes.values()) != plan["new_episodes"]:
                raise ValueError("E6 formal episode count differs from the reviewed worklist")

            frozen_runtime(args, identity)
            require_hash(args.manifest, digest)
            load_plan(args.manifest, args.project_root, calibration_lock=args.calibration_lock)
            bind_inputs(args.project_root, plan_items(plan))
            receipt.pop("active_run", None)
            receipt["phase"] = "complete"
        except BaseException as error:
            receipt.update(phase="failed", failed_phase=receipt.get("phase"), error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_receipt(path, receipt)
    return path


def verify_session(manifest: Path, project_root: Path, reference: Path, outputs: Path,
                   *, calibration_lock: Path | None = None) -> tuple[dict, dict, dict]:
    plan, digest = load_plan(manifest, project_root, calibration_lock=calibration_lock)
    phase = plan["phase"]
    root = output_path(outputs, phase)
    receipt, receipt_digest = load_json(output_path(root, "execution_receipt.json"))
    identity = receipt["identity"]
    if (
        receipt["stage"] != "e6" or receipt["schema_version"] != 1 or receipt["phase"] != "complete"
        or identity["phase"] != phase or identity["session"] != SESSION
        or identity["manifest_sha256"] != digest or identity["git_commit"] != git_commit(project_root)
        or identity["source_tree_sha256"] != source_fingerprint(project_root)
        or receipt["frozen_inputs"] != frozen_pins(plan)
        or set(receipt["runs"]) != {item["run_id"] for item in plan["runs"]}
    ):
        raise ValueError("E6 receipt is incomplete or differs from the reviewed worklist and checkout")
    verify_runtime_profile(plan, identity)

    def load(item, section, expected_hash=None):
        _, config = verified_config(manifest.parent, item)
        directory = output_path(output_path(root, section), item["run_id"])
        return read_result(directory, item, config, identity, expected_hash=expected_hash)

    hardware = verify_hardware(load, plan, SESSION, manifest, reference)
    repeats = verify_repeats(load, plan, SESSION)
    if hardware != receipt["hardware_preflight"] or repeats != receipt["task_preflights"]:
        raise ValueError("E6 preflight snapshots differ from their receipt")
    outcomes = {}
    for item in plan["runs"]:
        record = receipt["runs"][item["run_id"]]
        if record["episodes"] != item["eval_episodes"] * len(item["scenarios"]):
            raise ValueError(f"E6 receipt episode count is wrong for {item['run_id']}")
        rows, _ = load(item, "formal", record["summary_sha256"])
        add_outcomes(outcomes, item, rows)
    if sum(row["episodes"] for row in outcomes.values()) != plan["new_episodes"]:
        raise ValueError("E6 formal episode count differs from the reviewed worklist")
    if clean_flags(plan, outcomes) != receipt["clean_checks"]:
        raise ValueError("E6 clean F3 checks differ from their receipt")

    evidence = {
        "manifest_sha256": digest, "execution_receipt_sha256": receipt_digest,
        "git_commit": identity["git_commit"], "source_tree_sha256": identity["source_tree_sha256"],
        "gpu": {key: identity["gpu"][key] for key in GPU_FIELDS}, "package_versions": identity["package_versions"],
        "hardware_preflight": hardware, "task_preflights": repeats, "clean_checks": receipt["clean_checks"],
    }
    return plan, outcomes, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "reference", "outputs", "python"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--calibration-lock", type=Path)
    args = parser.parse_args()
    for name in ("manifest", "project_root", "reference", "outputs", "calibration_lock"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.resolve())
    args.python = args.python.absolute()
    print(run_session(args))


if __name__ == "__main__":
    main()
