"""Run or verify StackCube v2 main on the reviewed Colab T4 runtime."""

from __future__ import annotations

import argparse
from pathlib import Path

from prepare_stackcube_v2_main import EPISODES, ROOT, SESSION, STAGE, TASK, load_plan, plan_items
from run_e4 import (
    CLEAN, GPU_FIELDS, bind_inputs, exact_fields, formal_items, frozen_runtime, git_commit, record_run,
    results, run_one, save_run, verified_config, verify_hardware, verify_repeats, verify_snapshot,
)
from run_t6_batch import (
    evaluator_environment, gpu_fingerprint, lock_batch, output_path, read_json, require_hash,
    runtime_versions, sha256, source_fingerprint, write_receipt,
)


ABORT = "implementation_abort"


def verify_profile(plan: dict, identity: dict) -> None:
    reference = plan["hardware_gates"][SESSION]["reference"]
    gpu = {key: identity["gpu"][key] for key in GPU_FIELDS}
    if gpu["name"] != "Tesla T4" or gpu != reference["gpu"] or identity["package_versions"] != reference["package_versions"]:
        raise ValueError("StackCube v2 main requires the pinned PickCube Colab T4 runtime")


def add_outcomes(outcomes: dict, item: dict, rows: dict) -> None:
    for scene, row in rows.items():
        cell = (TASK, item["seed"], item["method_id"], scene)
        if cell in outcomes:
            raise ValueError(f"duplicate StackCube v2 evaluation cell: {cell}")
        outcomes[cell] = row


def clean_flags(plan: dict, outcomes: dict, seed: int) -> dict:
    count = plan["tasks"][TASK]["eval_episodes"]
    direct = outcomes[TASK, seed, "direct", CLEAN]
    upper = outcomes[TASK, seed, "upper_quantile", CLEAN]
    return exact_fields(direct, upper, count, dp=True, steps=True)


def run_session(args: argparse.Namespace) -> Path:
    plan, digest = load_plan(args.manifest, args.project_root)
    identity = {
        "session": SESSION, "manifest_sha256": digest, "retrain_lock_sha256": plan["retrain_lock_sha256"],
        "gpu": gpu_fingerprint(), "package_versions": runtime_versions(args.python),
        "source_tree_sha256": source_fingerprint(args.project_root), "git_commit": git_commit(args.project_root),
    }
    verify_profile(plan, identity)
    inputs = bind_inputs(args.project_root, plan_items(plan))
    root = output_path(args.outputs, STAGE)
    root.mkdir(parents=True, exist_ok=True)
    receipt_path = output_path(root, "execution_receipt.json")
    receipt = {"schema_version": 1, "stage": STAGE, "identity": identity, "runs": {}, "clean_checks": {}}
    outcomes = {}
    clean, delayed = formal_items(plan, SESSION)

    with lock_batch(root) as lock:
        if receipt_path.exists():
            raise FileExistsError("Existing StackCube v2 receipt requires inspection")
        try:
            env = evaluator_environment(root, args.project_root)

            def evaluate(item, section):
                directory = output_path(root, section)
                directory.mkdir(exist_ok=True)
                base_id = item["run_id"].split("_repeat_")[0]
                return run_one(args, item, identity, directory, inputs[base_id], lock, env)

            def phase(name):
                receipt["phase"] = name
                write_receipt(receipt_path, receipt)

            def formal(item):
                record_run(receipt_path, receipt, item)
                rows, summary_digest = evaluate(item, "formal")
                save_run(receipt, item, summary_digest)
                add_outcomes(outcomes, item, rows)
                write_receipt(receipt_path, receipt)

            phase("hardware_preflight")
            receipt["hardware_preflight"] = verify_hardware(evaluate, plan, SESSION, args.manifest, args.reference)
            phase("task_preflight")
            receipt["task_preflights"] = verify_repeats(evaluate, plan, SESSION)
            phase("clean_f3")
            for item in clean:
                formal(item)
                if item["method_id"] == "upper_quantile":
                    seed = item["seed"]
                    flags = clean_flags(plan, outcomes, seed)
                    receipt["clean_checks"][str(seed)] = flags
                    if not all(flags.values()):
                        receipt.pop("active_run")
                        receipt["f3_failed_seed"] = seed
                        receipt["phase"] = ABORT
                        return receipt_path
                    write_receipt(receipt_path, receipt)

            if set(receipt["clean_checks"]) != {str(seed) for seed in plan["seeds"]}:
                raise ValueError("All five bitwise clean gates must pass before delayed evaluation")
            phase("evaluating")
            for item in delayed:
                formal(item)
            if sum(result["episodes"] for result in outcomes.values()) != EPISODES:
                raise ValueError("StackCube v2 formal episode count differs from the locked plan")
            frozen_runtime(args, identity)
            require_hash(args.manifest, digest)
            load_plan(args.manifest, args.project_root)
            bind_inputs(args.project_root, plan_items(plan))
            receipt.pop("active_run")
            receipt["phase"] = "complete"
        except BaseException as error:
            receipt.update(phase="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_receipt(receipt_path, receipt)
    return receipt_path


def verify_session(manifest: Path, project_root: Path, reference: Path, outputs: Path) -> tuple[dict, dict, dict]:
    plan, digest = load_plan(manifest, project_root)
    root = output_path(outputs, STAGE)
    receipt_path = output_path(root, "execution_receipt.json")
    receipt = read_json(receipt_path)
    identity = receipt["identity"]
    clean, _ = formal_items(plan, SESSION)
    complete = receipt["phase"] == "complete"
    if (
        receipt["schema_version"] != 1 or receipt["stage"] != STAGE or receipt["phase"] not in ("complete", ABORT)
        or identity["session"] != SESSION or identity["manifest_sha256"] != digest
        or identity["retrain_lock_sha256"] != plan["retrain_lock_sha256"]
        or identity["git_commit"] != git_commit(project_root)
        or identity["source_tree_sha256"] != source_fingerprint(project_root)
    ):
        raise ValueError("StackCube v2 receipt is incomplete or differs from the reviewed checkout")
    verify_profile(plan, identity)
    if complete:
        items = plan["runs"]
    else:
        failed_seed = receipt["f3_failed_seed"]
        stop, = (
            index for index, item in enumerate(clean)
            if item["seed"] == failed_seed and item["method_id"] == "upper_quantile"
        )
        items = clean[:stop + 1]
    if set(receipt["runs"]) != {item["run_id"] for item in items}:
        raise ValueError("StackCube v2 receipt contains an unexpected set of formal runs")

    def load(item, section):
        _, config = verified_config(manifest.parent, item)
        directory = output_path(output_path(root, section), item["run_id"])
        verify_snapshot(directory, item, config, identity)
        path = output_path(directory, "summary.json")
        return results(read_json(path), item, identity), sha256(path)

    hardware = verify_hardware(load, plan, SESSION, manifest, reference)
    repeats = verify_repeats(load, plan, SESSION)
    if hardware != receipt["hardware_preflight"] or repeats != receipt["task_preflights"]:
        raise ValueError("StackCube v2 preflight snapshots differ from the receipt")

    outcomes, flags = {}, {}
    for item in items:
        rows, summary_digest = load(item, "formal")
        if receipt["runs"][item["run_id"]] != {
            "episodes": item["eval_episodes"] * len(item["scenarios"]), "summary_sha256": summary_digest,
        }:
            raise ValueError(f"StackCube v2 summary differs from the receipt: {item['run_id']}")
        add_outcomes(outcomes, item, rows)
        if item["scenarios"] == [CLEAN] and item["method_id"] == "upper_quantile":
            flags[str(item["seed"])] = clean_flags(plan, outcomes, item["seed"])
    failed = [seed for seed, row in flags.items() if not all(row.values())]
    expected_failures = [] if complete else [str(receipt["f3_failed_seed"])]
    count = sum(row["episodes"] for row in outcomes.values())
    if flags != receipt["clean_checks"] or failed != expected_failures or (complete and count != EPISODES):
        raise ValueError("StackCube v2 bitwise-gate evidence or episode count differs from the receipt")
    evidence = {
        "status": receipt["phase"], "manifest_sha256": digest, "execution_receipt_sha256": sha256(receipt_path),
        "git_commit": identity["git_commit"], "source_tree_sha256": identity["source_tree_sha256"],
        "gpu": {key: identity["gpu"][key] for key in GPU_FIELDS}, "package_versions": identity["package_versions"],
        "hardware_preflight": hardware, "task_preflights": repeats, "clean_checks": flags,
        "formal_episodes": count,
    }
    return plan, outcomes, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    for name in ("manifest", "reference", "outputs", "python", "maniskill-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name in ("project_root", "manifest", "reference", "outputs", "maniskill_root"):
        setattr(args, name, getattr(args, name).resolve())
    args.python = args.python.absolute()
    print(run_session(args))


if __name__ == "__main__":
    main()
