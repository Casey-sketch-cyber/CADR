"""Freeze the StackCube E6 calibration worklist after the reviewed retrain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aggregate_t6 import load_json, relative_file
from prepare_e2 import P2A_EVIDENCE_SHA256, P2A_PLAN_SHA256, canonical_digest
from prepare_e4 import descriptor, frozen_assets, hardware_gates, slice_scenarios
from prepare_t6 import write_config
from retrain_stackcube_dynamics import DATASET_PATH, load_reviewed_checkpoints, verify_candidate


ROOT = Path(__file__).resolve().parents[2]
STAGE = "stackcube_v2_e6_calibration"
SERIES = "ablation_v2_e6_calibration_stackcube"
TASK = "stackcube"
SESSION = "maniskill_dp"
SEEDS = (101, 102)
SCENARIOS = ("fixed_delay_2", "fixed_delay_4")
OFFSETS = {-1: "offset_neg1", 0: "offset_zero", 1: "offset_pos1"}
OFFSET_METHOD = "cadr_oracle_age_offset"
OFFSET_START = "first_arrival"
EVAL_EPISODES, EVAL_SEED = 20, 51_000_007
NEW_EPISODES = len(SEEDS) * len(SCENARIOS) * len(OFFSETS) * EVAL_EPISODES
# Claude reviewed and sealed the five new checkpoints in PR #82.
RETRAIN_LOCK_SHA256 = "6ced0f973099ab6fee2d1bd02bb7af9b3ea5007d249f79bbe917abf5ddab1dd7"
TEMPLATE_SHA256 = {
    101: "f3d5799996ad7856060fc69a8c9a80e888fb0d2ed5059926f18af61b0df692d3",
    102: "ace2dde4e1add717aa276cbefde395804fef18b57b476aba1295ea74a784cdb3",
}


def build_plan(project_root: Path, checkpoints: dict, candidate: dict, lock_sha256: str) -> tuple[dict, dict]:
    # Production obtains the pins from the shared Step 1 verifier before building this worklist.
    weights, _ = frozen_assets(project_root)
    gates, hardware_configs = hardware_gates(project_root)
    hardware = gates[SESSION]
    configs = {hardware["run_id"]: hardware_configs[hardware["run_id"]]}
    runs = []
    for seed in SEEDS:
        file = project_root / "configs" / f"generated_formal_v1_stackcube_synthetic_seed{seed}.json"
        template = json.loads(file.read_bytes())
        if canonical_digest(template) != TEMPLATE_SHA256[seed] or template["dataset_path"] != DATASET_PATH.as_posix():
            raise ValueError(f"Unexpected frozen StackCube v1 template: {file.name}")
        policy = f"runs/formal_v1_dp_stackcube_seed{seed}/checkpoints/best_eval_success_once.pt"
        inputs = [
            {"role": "policy", **weights[policy]}, {"role": "dynamics", **checkpoints[seed]},
            {"role": "dataset", **candidate["hdf5"]}, {"role": "dataset_metadata", **candidate["metadata"]},
        ]
        for offset, method in OFFSETS.items():
            config = dict(
                template, experiment_series=SERIES, scenarios=slice_scenarios(template, SCENARIOS),
                eval_episodes=EVAL_EPISODES, eval_seed=EVAL_SEED, record_success_steps=True,
                include_cadr_oracle_age=False, include_oracle_upper_bound=False, measure_controller_timing=False,
                evaluation_methods=[OFFSET_METHOD], required_methods=[OFFSET_METHOD],
                oracle_age_offset=offset, oracle_age_offset_start=OFFSET_START,
            )
            run_id = f"{TASK}_seed{seed}_{method}"
            item = descriptor(TASK, SESSION, run_id, method, config, inputs)
            configs[run_id] = config
            runs.append({**item, "offset": offset})

    first = runs[0]
    repeat_id = first["run_id"] + "_task_preflight"
    repeat_config = dict(configs[first["run_id"]], eval_episodes=2,
                         scenarios=configs[first["run_id"]]["scenarios"][:1])
    repeat = descriptor(TASK, SESSION, repeat_id, first["method_id"], repeat_config, first["inputs"])
    configs[repeat_id] = repeat_config
    plan = {
        "schema_version": 1, "stage": STAGE, "seeds": list(SEEDS), "scenarios": list(SCENARIOS),
        "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES, "new_episodes": NEW_EPISODES,
        "tasks": {TASK: {"session": SESSION, "primary_metric": "mean_success_occupancy", "unit": "pp"}},
        "retrain_lock_sha256": lock_sha256, "candidate": candidate,
        "p2a_plan_sha256": P2A_PLAN_SHA256, "p2a_evidence_sha256": P2A_EVIDENCE_SHA256,
        "hardware_gates": {SESSION: hardware}, "repeat_gates": {TASK: {**repeat, "offset": first["offset"]}},
        "runs": runs,
    }
    return plan, configs


def reviewed_plan(project_root: Path) -> tuple[dict, dict]:
    if RETRAIN_LOCK_SHA256 is None:
        raise ValueError("StackCube E6 calibration requires Claude's pinned retrain review lock")
    checkpoints = load_reviewed_checkpoints(project_root, RETRAIN_LOCK_SHA256)
    return build_plan(project_root, checkpoints, verify_candidate(project_root), RETRAIN_LOCK_SHA256)


def plan_items(plan: dict) -> list[dict]:
    return [plan["hardware_gates"][SESSION], plan["repeat_gates"][TASK], *plan["runs"]]


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("StackCube E6 calibration preparation requires an empty output directory")
    for item in plan_items(plan):
        write_config(output / item["config"], configs[item["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(manifest: Path, project_root: Path) -> tuple[dict, str]:
    plan, digest = load_json(manifest)
    expected, _ = reviewed_plan(project_root)
    if digest != canonical_digest(expected):
        raise ValueError("StackCube E6 calibration manifest differs from its reviewed worklist")
    for item in plan_items(plan):
        load_json(relative_file(manifest.resolve().parent, item["config"]), item["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(json.dumps({"stage": plan["stage"], "formal_configurations": len(plan["runs"]),
                      "new_episodes": plan["new_episodes"], "manifest_sha256": canonical_digest(plan)},
                     sort_keys=True))


if __name__ == "__main__":
    main()
