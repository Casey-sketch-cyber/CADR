"""Build and validate the two frozen E6 evaluation worklists."""

from __future__ import annotations

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from aggregate_t6 import load_json, relative_file
from prepare_e2 import P2A_EVIDENCE_SHA256, P2A_PLAN_SHA256, canonical_digest
from prepare_e4 import (
    CLEAN, IQL_DECISION_SCENARIOS, descriptor, formal_config, frozen_assets, hardware_gates,
    slice_scenarios, task_inputs,
)
from prepare_t6 import write_config


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("hopper", "walker2d", "halfcheetah")
PHASES = ("calibration", "holdout")
CALIBRATION_SEEDS = (101, 102)
HOLDOUT_SEEDS = (103, 104, 105)
CALIBRATION_SCENARIOS = ("fixed_delay_2", "fixed_delay_4")
HOLDOUT_SCENARIOS = (CLEAN, *IQL_DECISION_SCENARIOS)
EVAL_EPISODES = 20
CALIBRATION_EPISODES = 720
BASE_EVAL_SEED = 31_000_001
HOLDOUT_SEED_SHIFT = 10_000_000
OFFSET_METHOD = "cadr_oracle_age_offset"
OFFSET_START = "first_arrival"
OFFSETS = {"offset_neg1": -1, "offset_zero": 0, "offset_pos1": 1}
FIXED_QUANTILE = "upper_quantile_090"
CALIBRATED_QUANTILE = "upper_quantile_calibrated"
HOLDOUT_METHODS = ("direct", "in_order_age", "full_hazard_48", "full_hazard_12",
                   FIXED_QUANTILE, CALIBRATED_QUANTILE)
V1_TEMPLATES_SHA256 = "21031c44d79ed0fa9c43eed987f6fb3c4bd5d4f29c2e8bd4274ccba64c49677a"
CALIBRATION_PLAN_SHA256 = "79076635a18c854aac5b9f949f70f2309b9d70353af7ba0cacd45a1a8bcd29ca"
CALIBRATION_LOCK_FILE = Path("results/revision/E6/calibration/review_lock.json")
# This pin is set only in the Claude-reviewed calibration result PR.
CALIBRATION_LOCK_SHA256 = "7852d2c275329ff3e07bd1673eb605e58b7b1c3b87eee518c302878fe390650d"


def alpha_values(selected: dict) -> dict:
    if set(selected) != set(TASKS):
        raise ValueError("The E6 calibration lock must cover all three tasks")
    for task, value in selected.items():
        if type(value) not in (float, int):
            raise ValueError(f"Invalid E6 alpha for {task}")
        alpha = Decimal(str(value))
        if not alpha.is_finite() or not Decimal("0.10") <= alpha <= Decimal("0.95") or alpha % Decimal("0.05"):
            raise ValueError(f"Invalid E6 alpha for {task}: {value}")
    return {task: float(selected[task]) for task in TASKS}


def load_reviewed_json(path: Path, expected_hash: str) -> dict:
    # Git may convert the approved LF artifact to CRLF in a Windows checkout.
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch at {path}")
    return json.loads(content)


def read_calibration_lock(project_root: Path, lock_path: Path | None) -> dict:
    if CALIBRATION_LOCK_SHA256 is None:
        raise ValueError("E6 holdout is locked until Claude approves and pins the calibration result")
    lock_path = lock_path or project_root / CALIBRATION_LOCK_FILE
    lock = load_reviewed_json(lock_path, CALIBRATION_LOCK_SHA256)
    report = load_reviewed_json(lock_path.with_name("calibration.json"), lock["calibration_sha256"])
    if (
        lock["schema_version"] != 1 or lock["stage"] != "e6" or lock["phase"] != "calibration"
        or lock["status"] != "reviewed" or lock["reviewed_by"] != "Claude"
        or report["schema_version"] != 1 or report["stage"] != "e6" or report["phase"] != "calibration"
        or report["status"] != "complete" or report["new_episodes"] != CALIBRATION_EPISODES
        or lock["manifest_sha256"] != CALIBRATION_PLAN_SHA256
        or any(lock[key] != report[key] for key in (
            "manifest_sha256", "execution_receipt_sha256", "git_commit", "source_tree_sha256", "alpha_by_task",
        ))
        or not re.fullmatch(r"[0-9a-f]{40}", report["git_commit"])
        or not re.fullmatch(r"[0-9a-f]{64}", report["source_tree_sha256"])
        or not re.fullmatch(r"[0-9a-f]{64}", report["execution_receipt_sha256"])
    ):
        raise ValueError("The E6 calibration report does not match its reviewed lock")
    return {
        "sha256": CALIBRATION_LOCK_SHA256, "calibration_sha256": lock["calibration_sha256"],
        "manifest_sha256": report["manifest_sha256"], "execution_receipt_sha256": report["execution_receipt_sha256"],
        "git_commit": report["git_commit"], "source_tree_sha256": report["source_tree_sha256"],
        "alpha_by_task": alpha_values(report["alpha_by_task"]),
    }


def calibration_config(template: dict, task: str, offset: int) -> dict:
    return dict(
        template, experiment_series=f"ablation_v2_e6_calibration_{task}",
        scenarios=slice_scenarios(template, CALIBRATION_SCENARIOS), eval_episodes=EVAL_EPISODES,
        include_cadr_oracle_age=False, include_oracle_upper_bound=False,
        diagnostic_float64_dynamics=False, measure_controller_timing=False,
        evaluation_methods=[OFFSET_METHOD], required_methods=[OFFSET_METHOD],
        oracle_age_offset=offset, oracle_age_offset_start=OFFSET_START,
    )


def holdout_config(template: dict, task: str, method: str, scenes: tuple[str, ...], alpha: float | None) -> dict:
    tau = 12 if method == "full_hazard_12" or alpha is not None else 48
    if alpha is not None:
        base_method = "upper_quantile"
    elif method.startswith("full_hazard_"):
        base_method = "full_hazard"
    else:
        base_method = method
    config = formal_config(template, task, base_method, scenes, EVAL_EPISODES, {"tau": tau, "alpha": alpha})
    return dict(config, experiment_series=f"formal_v2_e6_holdout_{task}",
                eval_seed=template["eval_seed"] + HOLDOUT_SEED_SHIFT, posterior_decay_time=float(tau))


def frozen_templates(project_root: Path) -> dict:
    configs = project_root / "configs"
    names = [f"{task}_seed{seed}" for task in TASKS for seed in (*CALIBRATION_SEEDS, *HOLDOUT_SEEDS)]
    templates = {}
    for name in names:
        task, seed = name.split("_seed")
        path = configs / f"generated_formal_v1_{task}_cadr_seed{seed}.json"
        templates[name] = json.loads(path.read_bytes())
    if canonical_digest(templates) != V1_TEMPLATES_SHA256:
        raise ValueError("Frozen v1 templates differ from the reviewed E6 inputs")
    return templates


def build_plan(project_root: Path, phase: str, lock: dict | None) -> tuple[dict, dict]:
    if phase not in PHASES or (phase == "holdout") != (lock is not None):
        raise ValueError("E6 requires a calibration plan or a holdout plan with a reviewed calibration lock")
    calibration = phase == "calibration"
    alphas = {} if calibration else alpha_values(lock["alpha_by_task"])
    aliases = {task: FIXED_QUANTILE for task, alpha in alphas.items() if alpha == 0.90}
    scenarios = CALIBRATION_SCENARIOS if calibration else HOLDOUT_SCENARIOS
    seeds = CALIBRATION_SEEDS if calibration else HOLDOUT_SEEDS
    tasks, repeat_gates, clean, remaining, configs = {}, {}, [], [], {}
    templates = frozen_templates(project_root)
    weights, data = frozen_assets(project_root)
    hardware, hardware_configs = hardware_gates(project_root)
    gate = hardware["iql"]
    configs[gate["run_id"]] = hardware_configs[gate["run_id"]]

    def add(task, name, method, config, inputs, *, alpha=None, offset=None):
        item = descriptor(task, "iql", name, method, config, inputs, alpha)
        if offset is not None:
            item["offset"] = offset
        configs[name] = config
        return item

    for task in TASKS:
        active_quantile = aliases.get(task, CALIBRATED_QUANTILE)
        methods = tuple(OFFSETS) if calibration else tuple(
            method for method in HOLDOUT_METHODS if method != CALIBRATED_QUANTILE or task not in aliases
        )
        scenario_methods = {scene: [method for method in methods if scene == CLEAN or method != "direct"]
                            for scene in scenarios}
        tasks[task] = {
            "session": "iql", "methods": list(methods), "scenario_methods": scenario_methods,
            "scenarios": list(scenarios), "decision_scenarios": [] if calibration else list(IQL_DECISION_SCENARIOS),
            "eval_episodes": EVAL_EPISODES,
            "eval_seed": BASE_EVAL_SEED if calibration else BASE_EVAL_SEED + HOLDOUT_SEED_SHIFT,
            "primary_metric": "mean_return",
        }
        for seed in seeds:
            template = templates[f"{task}_seed{seed}"]
            inputs = task_inputs(task, seed, template, weights, data)
            for method in methods:
                base_name = f"{task}_seed{seed}_{method}"
                offset = OFFSETS.get(method)
                alpha = {FIXED_QUANTILE: 0.90, CALIBRATED_QUANTILE: alphas.get(task)}.get(method)
                if calibration:
                    config = calibration_config(template, task, offset)
                    remaining.append(add(task, base_name, method, config, inputs, offset=offset))
                elif method == "direct":
                    config = holdout_config(template, task, method, (CLEAN,), alpha)
                    clean.append(add(task, base_name, method, config, inputs))
                elif method == active_quantile:
                    clean_config = holdout_config(template, task, method, (CLEAN,), alpha)
                    delayed_config = holdout_config(template, task, method, IQL_DECISION_SCENARIOS, alpha)
                    clean.append(add(task, base_name + "_clean", method, clean_config, inputs, alpha=alpha))
                    remaining.append(add(task, base_name + "_delayed", method, delayed_config, inputs, alpha=alpha))
                else:
                    config = holdout_config(template, task, method, HOLDOUT_SCENARIOS, alpha)
                    remaining.append(add(task, base_name, method, config, inputs, alpha=alpha))
                if seed == seeds[0] and method == methods[0]:
                    repeat_config = dict(config, scenarios=config["scenarios"][:1], eval_episodes=2)
                    repeat_gates[task] = add(task, base_name + "_task_preflight", method, repeat_config,
                                             inputs, alpha=alpha, offset=offset)

    runs = clean + remaining
    episodes = sum(item["eval_episodes"] * len(item["scenarios"]) for item in runs)
    expected = CALIBRATION_EPISODES if calibration else 4680 - 300 * len(aliases)
    if episodes != expected:
        raise ValueError("The E6 worklist has incorrect episode coverage")
    plan = {
        "schema_version": 1, "stage": "e6", "phase": phase, "seeds": list(seeds),
        "tasks": tasks, "runs": runs, "new_episodes": episodes, "alpha_by_task": alphas,
        "upper_quantile_aliases": aliases, "hardware_gates": {"iql": gate}, "repeat_gates": repeat_gates,
        "p2a_plan_sha256": P2A_PLAN_SHA256, "p2a_evidence_sha256": P2A_EVIDENCE_SHA256,
    }
    if not calibration:
        plan["calibration_lock"] = lock
    return plan, configs


def reviewed_plan(project_root: Path, phase: str, calibration_lock: Path | None = None) -> tuple[dict, dict]:
    if phase == "calibration" and calibration_lock is not None:
        raise ValueError("The E6 calibration plan does not take a calibration lock")
    lock = read_calibration_lock(project_root, calibration_lock) if phase == "holdout" else None
    plan, configs = build_plan(project_root, phase, lock)
    if phase == "calibration" and canonical_digest(plan) != CALIBRATION_PLAN_SHA256:
        raise ValueError("E6 calibration worklist differs from its reviewed pin")
    return plan, configs


def plan_items(plan: dict) -> list[dict]:
    return [plan["hardware_gates"]["iql"], *plan["repeat_gates"].values(), *plan["runs"]]


def prepare(project_root: Path, output: Path, phase: str, calibration_lock: Path | None = None) -> dict:
    plan, configs = reviewed_plan(project_root, phase, calibration_lock)
    for item in plan_items(plan):
        write_config(output / item["config"], configs[item["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(manifest: Path, project_root: Path = ROOT, *, calibration_lock: Path | None = None) -> tuple[dict, str]:
    plan, digest = load_json(manifest)
    expected, _ = reviewed_plan(project_root, plan["phase"], calibration_lock)
    if digest != canonical_digest(expected):
        raise ValueError("E6 manifest differs from the reviewed worklist")
    for item in plan_items(plan):
        load_json(relative_file(manifest.resolve().parent, item["config"]), item["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--calibration-lock", type=Path)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve(), args.phase, args.calibration_lock)
    print(json.dumps({"phase": plan["phase"], "new_episodes": plan["new_episodes"],
                      "manifest_sha256": canonical_digest(plan)}, sort_keys=True))


if __name__ == "__main__":
    main()
