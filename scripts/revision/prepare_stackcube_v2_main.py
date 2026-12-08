"""Prepare the reviewed, independently scoped StackCube v2 main experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from prepare_e4 import archived_json, canonical_digest, descriptor, reviewed_plan as e4_plan, write_config
from retrain_stackcube_dynamics import load_reviewed_checkpoints, verify_candidate


ROOT = Path(__file__).resolve().parents[2]
STAGE = "stackcube_v2_main"
TASK = "stackcube"
SESSION = "maniskill_dp"
SERIES = "formal_v2_stackcube_main"
EPISODES = 1100
RUNS = 35
# Claude reviewed and sealed the five new checkpoints in PR #82.
RETRAIN_LOCK_SHA256 = "6ced0f973099ab6fee2d1bd02bb7af9b3ea5007d249f79bbe917abf5ddab1dd7"


def plan_items(plan: dict) -> list[dict]:
    return [plan["hardware_gates"][SESSION], plan["repeat_gates"][TASK], *plan["runs"]]


def build_plan(project_root: Path, checkpoints: dict, candidate: dict, lock_sha256: str) -> tuple[dict, dict]:
    original, configs = e4_plan(project_root)
    hardware = original["hardware_gates"][SESSION]
    preflight = original["repeat_gates"][TASK]
    result_configs = {hardware["run_id"]: configs[hardware["run_id"]]}

    def bind(item: dict) -> dict:
        pin_by_role = {
            "dynamics": checkpoints[item["seed"]],
            "dataset": candidate["hdf5"],
            "dataset_metadata": candidate["metadata"],
        }
        inputs = [{**pin_by_role.get(pin["role"], pin), "role": pin["role"]} for pin in item["inputs"]]
        config = {**configs[item["run_id"]], "experiment_series": SERIES}
        result_configs[item["run_id"]] = config
        return descriptor(TASK, SESSION, item["run_id"], item["method_id"], config, inputs, item.get("alpha"))

    runs = [bind(item) for item in original["runs"] if item["task"] == TASK]
    episodes = sum(item["eval_episodes"] * len(item["scenarios"]) for item in runs)
    if len(runs) != RUNS or episodes != EPISODES:
        raise ValueError("StackCube v2 main experiment must contain 35 configurations and 1,100 episodes")
    return {
        "schema_version": 1, "stage": STAGE, "seeds": original["seeds"],
        "selection": original["selection"], "tasks": {TASK: original["tasks"][TASK]},
        "p2a_plan_sha256": original["p2a_plan_sha256"], "p2a_evidence_sha256": original["p2a_evidence_sha256"],
        "retrain_lock_sha256": lock_sha256, "hardware_gates": {SESSION: hardware},
        "repeat_gates": {TASK: bind(preflight)}, "runs": runs, "new_episodes": episodes,
    }, result_configs


def reviewed_plan(project_root: Path) -> tuple[dict, dict]:
    if RETRAIN_LOCK_SHA256 is None:
        raise ValueError("StackCube v2 evaluation is locked until Claude approves the Step 1 checkpoint hashes")
    checkpoints = load_reviewed_checkpoints(project_root, RETRAIN_LOCK_SHA256)
    return build_plan(project_root, checkpoints, verify_candidate(project_root), RETRAIN_LOCK_SHA256)


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("StackCube v2 preparation requires an empty output directory")
    for item in plan_items(plan):
        write_config(output / item["config"], configs[item["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(path: Path, project_root: Path = ROOT) -> tuple[dict, str]:
    expected, _ = reviewed_plan(project_root)
    digest = canonical_digest(expected)
    plan = archived_json(path, digest)
    parent = path.resolve().parent
    for item in plan_items(plan):
        config = (parent / item["config"]).resolve()
        if not config.is_relative_to(parent):
            raise ValueError("StackCube v2 evaluation configuration escaped its plan directory")
        archived_json(config, item["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(f"Prepared {len(plan['runs'])} StackCube v2 configurations for {plan['new_episodes']} episodes.")


if __name__ == "__main__":
    main()
