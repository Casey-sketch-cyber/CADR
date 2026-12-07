#!/usr/bin/env python3
"""Run and verify the two reviewed E4 Colab T4 evaluation sessions."""

from __future__ import annotations

import argparse
from hashlib import sha256 as hash_bytes
import json
import math
from pathlib import Path
import struct
import subprocess

from aggregate_t6 import load_json, relative_file as archive_path
from prepare_e4 import load_plan
from run_t6_batch import (
    disable_core_dumps, evaluator_command, evaluator_environment, gpu_fingerprint, lock_batch,
    output_path, read_json, relative_file, require_hash, runtime_versions, sha256, source_fingerprint,
    write_receipt,
)


SESSIONS = ("iql", "maniskill_dp")
CLEAN = "clean_delay_0"
GPU_FIELDS = ("name", "memory.total", "driver_version")
RESULT_FIELDS = ("episode_seeds", "episode_lengths", "returns")
DP_FIELDS = ("successes", "successes_at_end", "success_occupancies")
STACKCUBE_VERDICT = "results/revision/E4/stackcube_equivalence.json"
MUJOCO_MANIFEST = "results/revision/E4/mujoco/manifest.json"
EQUIVALENT = "regenerated_content_equivalent"
VISIBILITY = {
    "iql": "delayed_observation_and_revealed_acks_only",
    "maniskill_dp": "received_observations_revealed_ACKs_and_executed_actions_only",
}


def git_commit(root: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def reviewed_json(root: Path, path: str) -> tuple[dict, str] | None:
    stored = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=root, capture_output=True, check=False)
    local = root / path
    if stored.returncode:
        if local.exists():
            raise ValueError(f"unreviewed evidence file: {path}")
        return None
    if not local.is_file() or local.read_bytes().replace(b"\r\n", b"\n") != stored.stdout.replace(b"\r\n", b"\n"):
        raise ValueError(f"reviewed evidence differs from the checkout: {path}")
    return json.loads(stored.stdout), hash_bytes(stored.stdout).hexdigest()


def stackcube_equivalence(root: Path) -> dict | None:
    from verify_stackcube_equivalence import checked_result

    evidence = reviewed_json(root, STACKCUBE_VERDICT)
    if evidence is None:
        return None
    report, digest = evidence
    record = {"status": checked_result(report), "report_sha256": digest}
    if record["status"] == EQUIVALENT:
        record["candidate_a"] = report["candidate_a"]
    return record


def bind_stackcube_candidate(item: dict, equivalence: dict | None) -> dict:
    """Apply the reviewed substitution to the StackCube HDF5 only."""
    if equivalence is None or item.get("task") != "stackcube":
        return item
    candidate = equivalence["candidate_a"]
    pins = item["inputs"]
    original, = (pin for pin in pins if pin["role"] == "dataset")
    metadata, = (pin for pin in pins if pin["role"] == "dataset_metadata")
    if candidate["metadata_sha256"] != metadata["sha256"]:
        raise ValueError("candidate A metadata differs from the frozen StackCube metadata")
    replacement = {**original, "bytes": candidate["bytes"], "sha256": candidate["sha256"]}
    return {**item, "inputs": [replacement if pin is original else pin for pin in pins]}


def verified_checkout(session: str, ident: dict, checkout: tuple, root: Path, receipt: Path) -> bool:
    observed = ident["git_commit"], ident["source_tree_sha256"]
    if observed == checkout:
        return True
    if session != "iql":
        return False
    prior = reviewed_json(root, MUJOCO_MANIFEST)
    if prior is None:
        return False
    manifest, _ = prior
    evidence = manifest["evidence"]
    return (
        manifest["scope"] == "mujoco_iql" and manifest["status"] == "mujoco_complete"
        and manifest["formal_episodes"]["completed"] == 6500
        and evidence["manifest_sha256"] == ident["manifest_sha256"]
        and observed == (evidence["git_commit"], evidence["source_tree_sha256"])
        and evidence["execution_receipt_sha256"] == sha256(receipt)
    )


def verified_config(inventory: Path, item: dict) -> tuple[Path, dict]:
    path = relative_file(inventory, item["config"])
    require_hash(path, item["config_sha256"])
    config = read_json(path)
    if (
        config["seed"] != item["seed"] or config["eval_seed"] != item["eval_seed"]
        or config["eval_episodes"] != item["eval_episodes"]
        or [row["name"] for row in config["scenarios"]] != item["scenarios"]
        or config["required_methods"] != [item["evaluator_method"]]
    ):
        raise ValueError(f"invalid E4 config binding for {item['run_id']}")
    return path, config


def bind_inputs(project_root: Path, items: list[dict]) -> dict:
    verified, by_run = {}, {}
    for item in items:
        roles = {}
        for pin in item["inputs"]:
            path = relative_file(project_root, pin["path"])
            role = pin["role"]
            declared_size = pin.get("bytes")
            if "bytes" in pin:
                if type(declared_size) is not int or declared_size < 0:
                    raise ValueError(f"invalid frozen input size for {role}: {path}")
            elif role != "dataset_metadata":
                raise ValueError(f"missing frozen input size for {role}: {path}")
            if path not in verified:
                require_hash(path, pin["sha256"])
                verified[path] = pin["sha256"], path.stat().st_size
            digest, actual_size = verified[path]
            if digest != pin["sha256"] or role in roles:
                raise ValueError(f"conflicting E4 asset descriptor for {pin['path']}")
            if declared_size is not None and declared_size != actual_size:
                raise ValueError(f"frozen input size mismatch: {path}")
            roles[role] = [(path, digest)]
        by_run[item["run_id"]] = roles
    return by_run


def results(summary: dict, item: dict, identity: dict, *, verify_timing=True) -> dict:
    session, key = item["session"], item["evaluation_key"]
    oracle = item["method_id"] == "cadr_oracle_age"
    runtime = summary["runtime"]
    if (
        summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
        or summary.get("deployment_parameter_updates") is not False
        or summary["information_boundary"] != VISIBILITY[session]
        or summary["evaluation_methods"] != [key]
        or runtime["device"] != identity["gpu"]["name"]
        or runtime["torch"] != identity["package_versions"]["torch"]
        or runtime["cuda"] != "12.8"
        or (session == "iql" and runtime["dynamics_rollout_dtype"] != "float32")
        or set(summary["evaluations"]) != set(item["scenarios"])
    ):
        raise ValueError(f"invalid E4 summary provenance or scenario set for {item['run_id']}")
    expected = [item["eval_seed"] + 100_003 * index for index in range(item["eval_episodes"])]
    output = {}
    for scenario in item["scenarios"]:
        chunk = summary["evaluations"][scenario]
        if set(chunk) - {key, "wall_seconds"}:
            raise ValueError(f"unexpected E4 methods in {item['run_id']}/{scenario}")
        row = chunk[key]
        lengths = row["episode_lengths"]
        if (
            row["method"] != item["evaluator_method"] or row["scenario"] != scenario
            or row["privileged_selected_age"] is not oracle
            or row["episodes"] != len(expected) or row["episode_seeds"] != expected
            or any(type(seed) is not int for seed in row["episode_seeds"])
            or len(lengths) != len(expected) or any(type(length) is not int or length <= 0 for length in lengths)
            or len(row["returns"]) != len(expected)
            or any(type(score) not in (float, int) or not math.isfinite(score) for score in row["returns"])
        ):
            raise ValueError(f"invalid E4 paired episodes in {item['run_id']}/{scenario}")
        if session == "maniskill_dp":
            for field in DP_FIELDS:
                if len(row[field]) != len(expected) or any(
                    type(value) not in (int, float) or not 0 <= value <= 1 for value in row[field]
                ):
                    raise ValueError(f"invalid E4 DP success metric {field} in {item['run_id']}/{scenario}")
            success = row.get("episode_success_steps")
            if success is not None and (len(success) != len(expected) or any(
                len(steps) != length or any(type(value) is not bool for value in steps)
                for steps, length in zip(success, lengths, strict=True)
            )):
                raise ValueError(f"invalid E4 step-level success array in {item['run_id']}/{scenario}")
        if verify_timing:
            timed = item.get("measure_controller_timing", False)
            timing = row.get("controller_timing")
            if timed:
                if (
                    timing is None or timing["scope"] != "controller.act"
                    or timing["cuda_synchronized"] is not True or timing["samples"] != sum(lengths)
                    or not 0 <= row["inference_ms_p50"] <= row["inference_ms_p95"] < float("inf")
                ):
                    raise ValueError(f"invalid synchronized timing for {item['run_id']}/{scenario}")
            elif timing is not None:
                raise ValueError(f"unexpected timing outside the reviewed E4 worklist: {item['run_id']}")
        output[scenario] = row
    return output


def verify_snapshot(directory: Path, item: dict, config: dict, identity: dict, resolved_inputs=None) -> None:
    if read_json(output_path(directory, "config.json")) != config:
        raise ValueError(f"evaluation config snapshot changed: {item['run_id']}")
    snapshot = read_json(output_path(directory, "inputs.json"))
    if snapshot["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]:
        raise ValueError(f"evaluation source snapshot changed: {item['run_id']}")
    pins = {pin["role"]: pin for pin in item["inputs"]}
    checkpoint = "base_checkpoint" if item["session"] == "iql" else "policy_checkpoint"
    keys = {checkpoint: "policy", "dynamics_checkpoint": "dynamics"}
    if item["session"] == "maniskill_dp":
        keys["dataset"] = "dataset"
    for label, role in keys.items():
        record, pin = snapshot[label], pins[role]
        if (
            record["sha256"] != pin["sha256"] or record["size_bytes"] != pin["bytes"]
            or (resolved_inputs is not None and record["path"] != str(resolved_inputs[role][0][0].resolve()))
        ):
            raise ValueError(f"frozen {role} snapshot changed: {item['run_id']}")


def frozen_runtime(args, identity: dict) -> None:
    if (
        gpu_fingerprint() != identity["gpu"]
        or source_fingerprint(args.project_root) != identity["source_tree_sha256"]
        or git_commit(args.project_root) != identity["git_commit"]
    ):
        raise ValueError("E4 runtime or reviewed source changed during the session")


def run_one(args, item, identity, root, resolved_inputs, lock_fd, env):
    config_path, config = verified_config(args.manifest.parent, item)
    run_id = item["run_id"]
    run_root = output_path(root, run_id)
    if run_root.exists():
        raise ValueError(f"previous E4 evaluation requires inspection: {run_id}")
    module_args = argparse.Namespace(
        task="hopper" if item["session"] == "iql" else "pickcube",
        python=args.python, maniskill_root=args.maniskill_root,
    )
    frozen_runtime(args, identity)
    command = evaluator_command(module_args, {"config_path": config_path}, resolved_inputs, run_root)
    with output_path(root, run_id + ".log").open("xb") as stream:
        subprocess.run(command, cwd=args.project_root, env=env, check=True, stdout=stream,
                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=(lock_fd,),
                       preexec_fn=disable_core_dumps)
    verify_snapshot(run_root, item, config, identity, resolved_inputs)
    filename = output_path(run_root, "summary.json")
    rows = results(read_json(filename), item, identity)
    return rows, sha256(filename)


def exact_fields(left: dict, right: dict, count: int, *, dp: bool, steps: bool = False) -> dict:
    flags = {}
    for field in (*RESULT_FIELDS, *(DP_FIELDS if dp else ())):
        a, b = left[field][:count], right[field][:count]
        if field not in RESULT_FIELDS[:2]:
            a, b = struct.pack(f"<{count}d", *a), struct.pack(f"<{count}d", *b)
        flags[field] = a == b
    if steps:
        flags["episode_success_steps"] = (
            "episode_success_steps" in left and "episode_success_steps" in right
            and left["episode_success_steps"][:count] == right["episode_success_steps"][:count]
        )
    return flags


def require_exact(flags: dict, purpose: str) -> None:
    failed = [field for field, exact in flags.items() if not exact]
    if failed:
        raise ValueError(f"{purpose} differs in {', '.join(failed)}")


def archive_gate(plan: dict, item: dict, root: Path) -> tuple[dict, dict]:
    """Read the pinned P2a single-method summary and exact matching scenario."""
    pin = item["reference"]
    inventory = root / "inventory"
    archived, _ = load_json(archive_path(inventory, "manifest.json"), plan["p2a_plan_sha256"])
    batch, = (row for row in archived["batches"] if row["batch_id"] == pin["batch_id"])
    descriptor, = (row for row in batch["runs"] if row["method_id"] == item["method_id"])
    folder = archive_path(root / "outputs", pin["batch_id"])
    receipt, _ = load_json(archive_path(folder, "batch_receipt.json"), pin["receipt_sha256"])
    record = receipt["runs"][item["method_id"]]
    identity = receipt["identity"]
    if (
        receipt["phase"] != "complete" or record["phase"] != "complete"
        or identity["manifest_sha256"] != plan["p2a_plan_sha256"]
        or identity["batch_id"] != pin["batch_id"] or identity["training_seed"] != item["seed"]
        or identity["task"] != item["task"] or receipt["run_plan"] != batch["runs"]
        or receipt["inputs"] != batch["inputs"] or item["inputs"] != batch["inputs"]
        or identity["package_versions"] != pin["package_versions"]
        or {field: identity["gpu"][field] for field in GPU_FIELDS} != pin["gpu"]
        or identity["source_tree_sha256"] != pin["source_tree_sha256"]
        or record["summary_sha256"] != pin["summary_sha256"]
        or descriptor["config_sha256"] != pin["config_sha256"]
        or descriptor["evaluation_key"] != item["evaluation_key"]
    ):
        raise ValueError(f"P2a hardware-reference identity changed for {item['session']}")
    config, _ = load_json(archive_path(inventory, descriptor["config"]), pin["config_sha256"])
    summary, _ = load_json(archive_path(folder, record["summary"]), pin["summary_sha256"])
    reference_scenes = [row for row in config["scenarios"] if row["name"] in item["scenarios"]]
    if (
        config["eval_seed"] != item["eval_seed"] or config["eval_episodes"] < item["eval_episodes"]
        or config["required_methods"] != [item["evaluator_method"]] or len(reference_scenes) != 1
    ):
        raise ValueError(f"P2a hardware-reference schedule differs for {item['session']}")
    archived_item = {**item, "eval_episodes": config["eval_episodes"],
                     "scenarios": [row["name"] for row in config["scenarios"]]}
    result = results(summary, archived_item, identity, verify_timing=False)
    reference_config = {**config, "scenarios": reference_scenes, "eval_episodes": item["eval_episodes"]}
    return reference_config, result[item["scenarios"][0]]


def task_names(plan, session):
    return [task for task, spec in plan["tasks"].items() if spec["session"] == session]


def verify_repeats(run, plan: dict, session: str) -> dict:
    records = {}
    for task in task_names(plan, session):
        item = plan["repeat_gates"][task]
        original_id = item["run_id"]
        trial_ids = [f"{original_id}_repeat_{trial}" for trial in (1, 2)]
        outcomes, hashes = zip(*(run({**item, "run_id": trial_id}, "preflight") for trial_id in trial_ids), strict=True)
        scene, = item["scenarios"]
        is_dp = session == "maniskill_dp"
        flags = exact_fields(outcomes[0][scene], outcomes[1][scene], 2, dp=is_dp, steps=is_dp)
        require_exact(flags, f"E4 task preflight for {task}")
        records[task] = {"status": "passed", "episodes_per_trial": 2, "scenario": scene,
                         "field_equal": flags, "trial_summary_sha256": dict(zip(trial_ids, hashes, strict=True))}
    return records


def verify_hardware(run, plan: dict, session: str, manifest: Path, reference: Path) -> dict:
    item = plan["hardware_gates"][session]
    baseline_config, baseline = archive_gate(plan, item, reference)
    _, config = verified_config(manifest.parent, item)
    if config != baseline_config:
        raise ValueError(f"E4 hardware gate config differs from the pinned archive for {session}")
    rows, digest = run(item, "preflight")
    scene, = item["scenarios"]
    flags = exact_fields(rows[scene], baseline, item["eval_episodes"], dp=session == "maniskill_dp")
    require_exact(flags, f"E4 hardware preflight for {session}")
    return {"status": "passed", "episodes": item["eval_episodes"], "field_equal": flags,
            "summary_sha256": digest, "reference_summary_sha256": item["reference"]["summary_sha256"]}


def formal_items(plan, session):
    runs = [item for item in plan["runs"] if item["session"] == session]
    clean = [item for item in runs if item["scenarios"] == [CLEAN]]
    delayed = [item for item in runs if item["scenarios"] != [CLEAN]]
    return clean, delayed


def clean_checks(rows, count, is_dp, task, seed):
    a, b = rows["direct"], rows["upper_quantile"]
    flags = exact_fields(a, b, count, dp=is_dp, steps=is_dp)
    require_exact(flags, f"E4 F3 clean equivalence for {task} seed {seed}")
    return flags


def run_session(args: argparse.Namespace) -> Path:
    plan, digest = load_plan(args.manifest, project_root=args.project_root)
    equivalence = stackcube_equivalence(args.project_root) if args.session == "maniskill_dp" else None
    if equivalence is not None and equivalence["status"] != EQUIVALENT:
        raise ValueError("the reviewed StackCube equivalence verdict does not permit formal evaluation")
    reference = plan["hardware_gates"][args.session]["reference"]
    gpu, packages = gpu_fingerprint(), runtime_versions(args.python)
    if (
        gpu["name"] != "Tesla T4" or {key: gpu[key] for key in GPU_FIELDS} != reference["gpu"]
        or packages != reference["package_versions"]
    ):
        raise ValueError(f"E4 requires original P2a Colab T4 and software for {args.session}")
    identity = {
        "session": args.session, "manifest_sha256": digest, "gpu": gpu, "package_versions": packages,
        "source_tree_sha256": source_fingerprint(args.project_root), "git_commit": git_commit(args.project_root),
    }
    clean, delayed = formal_items(plan, args.session)
    repeat = [item for task, item in plan["repeat_gates"].items() if task in task_names(plan, args.session)]
    all_items = [plan["hardware_gates"][args.session], *repeat, *clean, *delayed]
    all_items = [bind_stackcube_candidate(item, equivalence) for item in all_items]
    inputs = bind_inputs(args.project_root, all_items)
    root = output_path(args.outputs, args.session)
    root.mkdir(parents=True, exist_ok=True)
    path = output_path(root, "execution_receipt.json")
    receipt = {"schema_version": 1, "stage": "e4", "identity": identity, "runs": {}, "clean_checks": {}}
    if equivalence is not None:
        receipt["stackcube_equivalence"] = equivalence

    with lock_batch(root) as lock:
        if path.exists():
            raise ValueError("existing E4 receipt requires inspection before another launch")
        try:
            env = evaluator_environment(root, args.project_root)
            def run(item, section):
                item = bind_stackcube_candidate(item, equivalence)
                directory = output_path(root, section)
                directory.mkdir(exist_ok=True)
                origin = item["run_id"].split("_repeat_")[0]
                return run_one(args, item, identity, directory, inputs[origin], lock, env)

            receipt["phase"] = "hardware_preflight"
            write_receipt(path, receipt)
            receipt["hardware_preflight"] = verify_hardware(run, plan, args.session, args.manifest, args.reference)
            receipt["phase"] = "task_preflight"
            write_receipt(path, receipt)
            receipt["task_preflights"] = verify_repeats(run, plan, args.session)
            receipt["phase"] = "clean_f3"
            write_receipt(path, receipt)

            grouped = {}
            for item in clean:
                record_run(path, receipt, item)
                rows, checksum = run(item, "formal")
                save_run(receipt, item, checksum)
                task, seed = item["task"], item["seed"]
                pair = grouped.setdefault((task, seed), {})
                pair[item["method_id"]] = rows[CLEAN]
                if len(pair) == 2:
                    receipt["clean_checks"][f"{task}:{seed}"] = clean_checks(
                        pair, item["eval_episodes"], args.session == "maniskill_dp", task, seed,
                    )
                write_receipt(path, receipt)
            expected = {f"{task}:{seed}" for task in task_names(plan, args.session) for seed in plan["seeds"]}
            if set(receipt["clean_checks"]) != expected:
                raise ValueError("all task and seed clean F3 checks must pass before delayed evaluation")

            receipt["phase"] = "evaluating"
            for item in delayed:
                record_run(path, receipt, item)
                _, checksum = run(item, "formal")
                save_run(receipt, item, checksum)
                write_receipt(path, receipt)
            frozen_runtime(args, identity)
            if equivalence is not None and stackcube_equivalence(args.project_root) != equivalence:
                raise ValueError("the reviewed StackCube equivalence evidence changed during evaluation")
            require_hash(args.manifest, digest)
            bind_inputs(args.project_root, all_items)
            receipt.pop("active_run", None)
            receipt["phase"] = "complete"
        except BaseException as error:
            receipt["phase"] = "failed"
            receipt["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            write_receipt(path, receipt)
    return path


def record_run(path, receipt, item):
    receipt["active_run"] = item["run_id"]
    write_receipt(path, receipt)


def save_run(receipt, item, checksum):
    receipt["runs"][item["run_id"]] = {
        "episodes": item["eval_episodes"] * len(item["scenarios"]), "summary_sha256": checksum,
    }


def aggregate_sessions(args):
    from aggregate_e4 import aggregate

    plan, digest = load_plan(args.manifest, project_root=args.project_root)
    outcomes, flags, evidence = {}, {}, {"manifest_sha256": digest, "sessions": {}}
    equivalence = stackcube_equivalence(args.project_root)
    unavailable = equivalence is not None and equivalence["status"] != EQUIVALENT
    if equivalence is not None:
        evidence["stackcube_equivalence"] = equivalence
    if unavailable:
        stack_root = output_path(args.outputs, "maniskill_dp")
        if stack_root.exists() and any(stack_root.iterdir()):
            raise ValueError("incomplete-no-StackCube requires no StackCube evaluation artifacts")
    checkout = git_commit(args.project_root), source_fingerprint(args.project_root)
    for session in SESSIONS:
        if unavailable and session == "maniskill_dp":
            continue
        root = output_path(args.outputs, session)
        path = output_path(root, "execution_receipt.json")
        receipt = read_json(path)
        gate = plan["hardware_gates"][session]["reference"]
        ident = receipt["identity"]
        clean, delayed = formal_items(plan, session)
        items = [*clean, *delayed]
        if (
            receipt["phase"] != "complete" or receipt["stage"] != "e4" or receipt["schema_version"] != 1
            or ident["session"] != session or ident["manifest_sha256"] != digest
            or not verified_checkout(session, ident, checkout, args.project_root, path)
            or {key: ident["gpu"][key] for key in GPU_FIELDS} != gate["gpu"]
            or ident["package_versions"] != gate["package_versions"]
            or set(receipt["runs"]) != {item["run_id"] for item in items}
            or receipt.get("stackcube_equivalence") != (equivalence if session == "maniskill_dp" else None)
        ):
            raise ValueError(f"incomplete or mismatched E4 run receipt for {session}")

        def load(item, section):
            if session == "maniskill_dp":
                item = bind_stackcube_candidate(item, equivalence)
            _, config = verified_config(args.manifest.parent, item)
            directory = output_path(output_path(root, section), item["run_id"])
            verify_snapshot(directory, item, config, ident)
            summary_file = output_path(directory, "summary.json")
            return results(read_json(summary_file), item, ident), sha256(summary_file)

        if verify_hardware(load, plan, session, args.manifest, args.reference) != receipt["hardware_preflight"]:
            raise ValueError(f"saved E4 hardware preflight does not match its receipt: {session}")
        if verify_repeats(load, plan, session) != receipt["task_preflights"]:
            raise ValueError(f"saved E4 task preflights do not match their receipt: {session}")
        for item in items:
            rows, checksum = load(item, "formal")
            if receipt["runs"][item["run_id"]] != {
                "episodes": item["eval_episodes"] * len(item["scenarios"]), "summary_sha256": checksum,
            }:
                raise ValueError(f"saved E4 run does not match its receipt: {item['run_id']}")
            for scene, row in rows.items():
                key = (item["task"], item["seed"], item["method_id"], scene)
                if key in outcomes:
                    raise ValueError(f"duplicate E4 evaluation cell: {key}")
                outcomes[key] = row
        for task in task_names(plan, session):
            for seed in plan["seeds"]:
                pair = {method: outcomes[task, seed, method, CLEAN] for method in ("direct", "upper_quantile")}
                observed = clean_checks(pair, plan["tasks"][task]["eval_episodes"], session == "maniskill_dp", task, seed)
                if observed != receipt["clean_checks"][f"{task}:{seed}"]:
                    raise ValueError(f"saved E4 clean gate does not match its receipt: {task}/{seed}")
                flags[task, seed] = True
        evidence["sessions"][session] = {
            "receipt_sha256": sha256(path), "git_commit": ident["git_commit"],
            "source_tree_sha256": ident["source_tree_sha256"],
            "gpu": {key: ident["gpu"][key] for key in GPU_FIELDS}, "package_versions": ident["package_versions"],
            "hardware_preflight": receipt["hardware_preflight"], "task_preflights": receipt["task_preflights"],
            "formal_episodes": sum(row["episodes"] for row in receipt["runs"].values()),
        }
    expected = sum(item["eval_episodes"] * len(item["scenarios"]) for item in plan["runs"]
                   if not unavailable or item["session"] == "iql")
    if sum(row["episodes"] for row in outcomes.values()) != expected:
        raise ValueError("E4 formal episodes do not cover the reviewed worklist")
    return aggregate(plan, outcomes, flags, evidence, args.output, project_root=args.project_root,
                     stackcube_unavailable=unavailable)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one reviewed session")
    combine = commands.add_parser("aggregate", help="verify the E4 archives and the reviewed StackCube disposition")
    for command in (run, combine):
        for name in ("manifest", "project-root", "reference", "outputs"):
            command.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--session", choices=SESSIONS, required=True)
    run.add_argument("--python", type=Path, required=True)
    run.add_argument("--maniskill-root", type=Path)
    combine.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ("manifest", "project_root", "reference", "outputs"):
        setattr(args, name, getattr(args, name).resolve())
    if args.command == "run":
        if args.session == "maniskill_dp" and args.maniskill_root is None:
            run.error("--maniskill-root is required for the ManiSkill session")
        args.python = args.python.absolute()
        if args.maniskill_root is not None:
            args.maniskill_root = args.maniskill_root.resolve(strict=True)
        print(run_session(args))
    else:
        args.output = args.output.resolve()
        aggregate_sessions(args)


if __name__ == "__main__":
    main()
