"""Materialize the frozen E4 cross-task plan and both preflight layers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prepare_dm4prime import p2a_reference
from prepare_e2 import (
    P2A_EVIDENCE, P2A_EVIDENCE_SHA256, P2A_PLAN, P2A_PLAN_SHA256, canonical_digest, run_descriptor,
)
from prepare_e3 import E2_SELECTION, E2_SELECTION_SHA256, LOCKED_ALPHA, LOCKED_TAU
from prepare_p2b1 import archived_json
from prepare_t6 import method_settings, read_data_index, read_index, write_config


ROOT = Path(__file__).resolve().parents[2]
SEEDS = (101, 102, 103, 104, 105)
CLEAN = "clean_delay_0"
METHODS = ("direct", "full_hazard", "in_order_age", "upper_quantile", "cadr_oracle_age")
CLEAN_ARMS = ("direct", "upper_quantile")
IQL_DECISION_SCENARIOS = (
    "drifting_to_long_delay", "markov_switching", "ood_support_shift", "ood_changepoint",
)
STACK_DECISION_SCENARIOS = ("markov_switching", "ood_changepoint", "ood_drifting")
TASKS = ("walker2d", "halfcheetah", "stackcube")
# task: session, selected delay scenarios, decision scenarios, episodes, legacy tau
DESIGNS = {
    "walker2d": (
        "iql",
        (CLEAN, "fixed_delay_8", "iid_in_support", "markov_switching", "changepoint_in_support",
         "drifting_to_long_delay", "ood_support_shift", "ood_changepoint"),
        IQL_DECISION_SCENARIOS, 20, 48,
    ),
    "halfcheetah": ("iql", (CLEAN, *IQL_DECISION_SCENARIOS), IQL_DECISION_SCENARIOS, 20, 48),
    "stackcube": ("maniskill_dp", (CLEAN, "fixed_delay_4", *STACK_DECISION_SCENARIOS),
                  STACK_DECISION_SCENARIOS, 10, 24),
}
HARDWARE_GATES = {
    "iql": ("hopper", 103, "fixed_delay_8", 20),
    "maniskill_dp": ("pickcube", 101, "fixed_delay_8", 2),
}
DP_SECONDARY_METRICS = ("success_at_end_rate", "success_once_rate", "mean_post_change_success_occupancy")
# These index rows omit digests. The pins are SHA-256 over the author's retained
# metadata files, whose byte counts match the original download manifests.
METADATA_SHA256 = {
    "datasets/minari/mujoco/halfcheetah/medium-v0/data/metadata.json":
        "c622c34764eb243eaff19a6aa5c3ab75991434c0ad05c42abdf2a53281a4f277",
    "datasets/minari/mujoco/walker2d/medium-v0/data/metadata.json":
        "41e1b9a5560eaffdc414a97c2ccf004535e50a10dd1855bbb386980e10cd686b",
}


def frozen_assets(root: Path) -> tuple[dict, dict]:
    index = root / "docs/revision/handoff"
    weights = read_index(index / "checkpoint_index.csv", "recorded_sha256", "bytes")
    data = read_data_index(index)
    for path, digest in METADATA_SHA256.items():
        if path in data:
            if data[path]["sha256"] != digest:
                raise ValueError(f"retained metadata differs from the E4 pin: {path}")
        else:
            data[path] = {"path": path, "sha256": digest}
    return weights, data


def task_inputs(task: str, seed: int, template: dict, weights: dict, data: dict) -> list[dict]:
    if task == "stackcube":
        dataset = template["dataset_path"]
        policy = f"runs/formal_v1_dp_{task}_seed{seed}/checkpoints/best_eval_success_once.pt"
        dynamics = f"runs/formal_v1_dp_dynamics_{task}_seed{seed}/dynamics_checkpoint.pt"
        metadata = Path(dataset).with_suffix(".json").as_posix()
    else:
        dataset = f"datasets/minari/{template['dataset_id']}/data/main_data.hdf5"
        policy = f"runs/formal_v1_iql_{task}_seed{seed}/checkpoint.pt"
        dynamics = f"runs/formal_v1_cadr_{task}_seed{seed}/dynamics_checkpoint.pt"
        metadata = Path(dataset).with_name("metadata.json").as_posix()
    return [
        {"role": "policy", **weights[policy]}, {"role": "dynamics", **weights[dynamics]},
        {"role": "dataset", **data[dataset]}, {"role": "dataset_metadata", **data[metadata]},
    ]


def slice_scenarios(template: dict, names: tuple[str, ...]) -> list[dict]:
    by_name = {scene["name"]: scene for scene in template["scenarios"]}
    if len(by_name) != len(template["scenarios"]) or any(name not in by_name for name in names):
        raise ValueError(f"source template lacks unique E4 scenarios: {names}")
    return [by_name[name] for name in names]


def descriptor(
    task: str, session: str, run_id: str, method: str, config: dict, inputs: list[dict],
    alpha: float | None = None,
) -> dict:
    item = run_descriptor({"training_seed": config["seed"], "inputs": inputs}, config, method, run_id, alpha)
    return {
        **item, "task": task, "session": session, "eval_seed": config["eval_seed"],
        "eval_episodes": config["eval_episodes"], "measure_controller_timing": config["measure_controller_timing"],
        "record_success_steps": config.get("record_success_steps", False),
    }


def formal_config(
    template: dict, task: str, method: str, scenarios: tuple[str, ...], episodes: int,
    selection: dict, *, timing: bool = False, success_steps: bool = False,
) -> dict:
    # The prior T6 helper names its DP branch after the one DP task in P2a.
    is_dp = task == "stackcube"
    base_task = "pickcube" if is_dp else task
    base_method = "full_hazard" if method == "upper_quantile" else method
    config, _ = method_settings(template, base_task, base_method)
    config.update(
        experiment_series=f"formal_v2_e4_{task}",
        scenarios=slice_scenarios(template, scenarios), eval_episodes=episodes,
        measure_controller_timing=timing,
    )
    if is_dp:
        config["cadr_act_horizon"] = 8
    if success_steps:
        config["record_success_steps"] = True
    if method == "upper_quantile":
        label = f"upper_quantile_a{selection['alpha'] * 100:02.0f}"
        config.update(
            age_decision_rule="upper_quantile", aggregation="action_mean",
            age_quantile=selection["alpha"], posterior_decay_time=float(selection["tau"]),
            evaluation_methods=[f"cadr_dp_{label}" if is_dp else "cadr"], required_methods=[label],
        )
    return config


def hardware_gates(project_root: Path) -> tuple[dict, dict]:
    p2a = archived_json(project_root / P2A_PLAN, P2A_PLAN_SHA256)
    evidence = archived_json(project_root / P2A_EVIDENCE, P2A_EVIDENCE_SHA256)
    if evidence["plan_sha256"] != P2A_PLAN_SHA256 or evidence["verified_episodes"] != 13_200:
        raise ValueError("published P2a evidence has unexpected plan digest or coverage")
    batches = {(row["task"], row["training_seed"]): row for row in p2a["batches"]}
    public = {(row["task"], row["training_seed"]): row for row in evidence["batches"]}
    gates, configs = {}, {}
    for session, (task, seed, scene, episodes) in HARDWARE_GATES.items():
        batch = batches[task, seed]
        template = archived_json(project_root / batch["source_config"], batch["source_config_sha256"])
        source = next(row for row in batch["runs"] if row["method_id"] == "in_order_age")
        original, key = method_settings(template, task, source["method_id"])
        if (
            key != source["evaluation_key"] or canonical_digest(original) != source["config_sha256"]
            or original["seed"] != seed or original["eval_episodes"] != batch["eval_episodes"]
        ):
            raise ValueError(f"P2a configuration differs for archived hardware gate: {task}")
        reference = p2a_reference(batch, source, original, public[task, seed])
        reference.update(
            task=task, scenarios=batch["scenarios"],
            eval_episodes=batch["eval_episodes"], eval_seed=original["eval_seed"],
        )
        run_id = f"{task}_seed{seed}_in_order_age_hardware_preflight"
        config = dict(original, scenarios=slice_scenarios(original, (scene,)), eval_episodes=episodes)
        gates[session] = {
            **descriptor(task, session, run_id, source["method_id"], config, batch["inputs"]),
            "reference": reference,
        }
        configs[run_id] = config
    return gates, configs


def reviewed_plan(project_root: Path) -> tuple[dict, dict[str, dict]]:
    lock = archived_json(project_root / E2_SELECTION, E2_SELECTION_SHA256)
    tau, alpha = lock["selected"]["tau"], lock["selected"]["alpha"]
    if (tau, alpha) != (LOCKED_TAU, LOCKED_ALPHA):
        raise ValueError("published E2 selection differs from the reviewed E4 parameter lock")
    selection = {"tau": tau, "alpha": alpha, "sha256": E2_SELECTION_SHA256, "path": E2_SELECTION.as_posix()}
    weights, data = frozen_assets(project_root)
    hardware, configs = hardware_gates(project_root)
    clean_runs, other_runs, repeat, tasks = [], [], {}, {}
    for task in TASKS:
        session, scenarios, decision, eval_episodes, legacy_tau = DESIGNS[task]
        is_dp = session == "maniskill_dp"
        suffix = "synthetic" if is_dp else "cadr"
        eval_seed = 51000007 if is_dp else 31000001
        scenario_methods = {
            scene: list(CLEAN_ARMS if is_dp and scene == CLEAN else METHODS)
            for scene in scenarios
        }
        tasks[task] = {
            "session": session, "scenarios": list(scenarios), "decision_scenarios": list(decision),
            "eval_episodes": eval_episodes, "eval_seed": eval_seed, "legacy_tau": legacy_tau,
            "primary_metric": "mean_success_occupancy" if is_dp else "mean_return",
            "secondary_metrics": list(DP_SECONDARY_METRICS) if is_dp else [],
            "methods": list(METHODS), "scenario_methods": scenario_methods,
        }
        for seed in SEEDS:
            path = project_root / "configs" / f"generated_formal_v1_{task}_{suffix}_seed{seed}.json"
            template = json.loads(path.read_bytes())
            if (
                template["seed"] != seed or template["eval_seed"] != eval_seed
                or template["posterior_decay_time"] != legacy_tau
                or (is_dp and template["act_horizon"] != 8)
            ):
                raise ValueError(f"invalid frozen E4 source template: {path}")
            inputs = task_inputs(task, seed, template, weights, data)
            timing = seed == 101 and task in {"walker2d", "stackcube"}
            if seed == 101:
                run_id = f"{task}_seed{seed}_in_order_age_task_preflight"
                config = formal_config(template, task, "in_order_age", (scenarios[1],), 2, selection,
                                       success_steps=is_dp)
                repeat[task] = descriptor(task, session, run_id, "in_order_age", config, inputs)
                configs[run_id] = config
            for method in METHODS:
                if method in CLEAN_ARMS:
                    partitions = (("clean", (CLEAN,)), ("delayed", scenarios[1:]))
                else:
                    partitions = (("", scenarios[1:] if is_dp else scenarios),)
                for partition, names in partitions:
                    run_id = f"{task}_seed{seed}_{method}" + (f"_{partition}" if partition else "")
                    config = formal_config(template, task, method, names, eval_episodes, selection,
                                           timing=timing, success_steps=is_dp and partition == "clean")
                    item = descriptor(task, session, run_id, method, config, inputs,
                                      alpha if method == "upper_quantile" else None)
                    (clean_runs if partition == "clean" else other_runs).append(item)
                    configs[run_id] = config
    runs = clean_runs + other_runs
    new_episodes = sum(len(row["scenarios"]) * row["eval_episodes"] for row in runs)
    if len(runs) != 105 or new_episodes != 7600:
        raise ValueError("the reviewed E4 evaluation matrix is incomplete")
    return {
        "schema_version": 1, "stage": "e4", "seeds": list(SEEDS), "selection": selection,
        "p2a_plan_sha256": P2A_PLAN_SHA256, "p2a_evidence_sha256": P2A_EVIDENCE_SHA256,
        "tasks": tasks, "hardware_gates": hardware, "repeat_gates": repeat, "runs": runs,
        "new_episodes": new_episodes,
    }, configs


def plan_runs(plan: dict) -> list[dict]:
    return [*plan["hardware_gates"].values(), *plan["repeat_gates"].values(), *plan["runs"]]


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    for run in plan_runs(plan):
        write_config(output / run["config"], configs[run["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(path: Path, project_root: Path = ROOT) -> tuple[dict, str]:
    expected, _ = reviewed_plan(project_root)
    digest = canonical_digest(expected)
    plan = archived_json(path, digest)
    parent = path.resolve().parent
    for run in plan_runs(plan):
        config_path = (parent / run["config"]).resolve()
        if not config_path.is_relative_to(parent):
            raise ValueError(f"E4 configuration escapes the plan: {config_path}")
        archived_json(config_path, run["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(json.dumps({"stage": plan["stage"], "new_episodes": plan["new_episodes"], "runs": len(plan["runs"])}))


if __name__ == "__main__":
    main()
