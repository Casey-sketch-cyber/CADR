"""Materialize the reviewed Hopper selection grid without modifying P2a configs."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from prepare_p2b1 import EVAL_EPISODES, P2A_PLAN, P2A_PLAN_SHA256, SEEDS, archived_json
from prepare_t6 import method_settings, write_config


ROOT = Path(__file__).resolve().parents[2]
P2A_EVIDENCE = Path("results/revision/T6/manifest.json")
P2A_EVIDENCE_SHA256 = "0dffc0060bfd3e7a6c14708780bcd468fe4799d3f813a68f363286e89b270c38"
SERIES = "ablation_v2_e2_hopper"
EVAL_SEED = 31000001
SCENARIOS = (
    "clean_delay_0", "fixed_delay_1", "fixed_delay_2", "fixed_delay_4", "fixed_delay_8",
    "fixed_delay_16", "iid_in_support", "markov_switching", "changepoint_in_support",
    "drifting_to_long_delay", "ood_support_shift", "ood_changepoint",
)
DECISION_SCENARIOS = ("drifting_to_long_delay", "markov_switching", "ood_support_shift", "ood_changepoint")
TAUS = (8, 12, 48)
ALPHAS = ((0.75, "a75"), (0.9, "a90"), (0.95, "a95"))
CONTROLS = ("ack_map_hazard", "full_hazard")
REFERENCE_METHOD = "in_order_age"


def canonical_digest(value: dict) -> str:
    content = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return sha256(content.encode("utf-8")).hexdigest()


def archived_method(template: dict, batch: dict, method_id: str) -> tuple[dict, dict]:
    descriptor = next(run for run in batch["runs"] if run["method_id"] == method_id)
    config, key = method_settings(template, "hopper", method_id)
    if key != descriptor["evaluation_key"] or canonical_digest(config) != descriptor["config_sha256"]:
        raise ValueError(f"P2a {method_id} config does not reproduce for {batch['batch_id']}")
    if (
        tuple(scene["name"] for scene in config["scenarios"]) != SCENARIOS
        or config["seed"] != batch["training_seed"] or config["eval_seed"] != EVAL_SEED
        or config["eval_episodes"] != EVAL_EPISODES
    ):
        raise ValueError(f"P2a {method_id} scenario or seed pairing differs for {batch['batch_id']}")
    return config, descriptor


def reference_descriptor(batch: dict, descriptor: dict, config: dict, public: dict) -> dict:
    result = public["methods"][REFERENCE_METHOD]
    evaluator_method, = config["required_methods"]
    if (
        public["status"] != "complete" or public["batch_id"] != batch["batch_id"]
        or public["gpu_model"] != "Tesla T4"
        or result["evaluation_key"] != descriptor["evaluation_key"]
        or result["evaluator_method"] != evaluator_method
        or result["config_sha256"] != descriptor["config_sha256"]
    ):
        raise ValueError(f"published in-order evidence differs for {batch['batch_id']}")
    return {
        "seed": batch["training_seed"],
        "batch_id": batch["batch_id"],
        "method_id": REFERENCE_METHOD,
        "evaluation_key": descriptor["evaluation_key"],
        "evaluator_method": evaluator_method,
        "config": descriptor["config"],
        "config_sha256": descriptor["config_sha256"],
        "receipt_sha256": public["receipt_sha256"],
        "summary_sha256": result["summary_sha256"],
        "source_tree_sha256": public["source_tree_sha256"],
        "gpu": {
            "name": public["gpu_model"], "memory.total": public["gpu_memory_mib"],
            "driver_version": public["driver"],
        },
        "package_versions": public["package_versions"],
        "inputs": batch["inputs"],
    }


def add_run(
    runs: list[dict], configs: dict[str, dict], batch: dict, config: dict,
    method_id: str, tau: int, alpha: float | None = None, tag: str = "",
) -> None:
    seed = batch["training_seed"]
    evaluation_key, = config["evaluation_methods"]
    evaluator_method, = config["required_methods"]
    run_id = f"hopper_seed{seed}_{method_id}_tau{tau}{tag}"
    runs.append({
        "run_id": run_id, "seed": seed, "method_id": method_id, "tau": tau, "alpha": alpha,
        "evaluation_key": evaluation_key, "evaluator_method": evaluator_method,
        "config": f"configs/{run_id}.json", "config_sha256": canonical_digest(config),
        "scenarios": list(SCENARIOS), "inputs": batch["inputs"],
    })
    configs[run_id] = config


def reviewed_plan(project_root: Path) -> tuple[dict, dict[str, dict]]:
    p2a = archived_json(project_root / P2A_PLAN, P2A_PLAN_SHA256)
    evidence = archived_json(project_root / P2A_EVIDENCE, P2A_EVIDENCE_SHA256)
    if evidence["plan_sha256"] != P2A_PLAN_SHA256 or evidence["verified_episodes"] != 13_200:
        raise ValueError("published P2a evidence has unexpected plan digest or coverage")
    batches = {row["training_seed"]: row for row in p2a["batches"] if row["task"] == "hopper"}
    public = {row["training_seed"]: row for row in evidence["batches"] if row["task"] == "hopper"}
    runs, configs, references = [], {}, []
    for seed in SEEDS:
        batch = batches[seed]
        template = archived_json(project_root / batch["source_config"], batch["source_config_sha256"])
        reference, descriptor = archived_method(template, batch, REFERENCE_METHOD)
        references.append(reference_descriptor(batch, descriptor, reference, public[seed]))
        hazard, _ = archived_method(template, batch, "full_hazard")
        for tau in TAUS:
            for alpha, tag in ALPHAS:
                config = dict(
                    hazard, experiment_series=SERIES, age_decision_rule="upper_quantile",
                    aggregation="action_mean", age_quantile=alpha, posterior_decay_time=float(tau),
                    required_methods=[f"upper_quantile_{tag}"],
                )
                add_run(runs, configs, batch, config, "upper_quantile", tau, alpha, f"_{tag}")
        for method in CONTROLS:
            control, _ = archived_method(template, batch, method)
            config = dict(control, experiment_series=SERIES, posterior_decay_time=12.0)
            add_run(runs, configs, batch, config, method, 12)
    if any(references[0][key] != references[1][key] for key in ("gpu", "package_versions")):
        raise ValueError("published P2a Hopper references use different hardware or software")

    plan = {
        "schema_version": 1, "stage": "e2", "p2a_plan_sha256": P2A_PLAN_SHA256,
        "p2a_evidence_sha256": P2A_EVIDENCE_SHA256, "scenarios": list(SCENARIOS),
        "decision_scenarios": list(DECISION_SCENARIOS), "eval_seed": EVAL_SEED,
        "eval_episodes": EVAL_EPISODES,
        "new_episodes": len(runs) * len(SCENARIOS) * EVAL_EPISODES,
        "reference_episodes": len(references) * len(SCENARIOS) * EVAL_EPISODES,
        "runs": runs, "references": references,
        "selection_rule": {
            "method_id": "upper_quantile", "baseline": REFERENCE_METHOD,
            "metric": "mean_paired_raw_return_delta", "tie_break": ["larger_alpha", "larger_tau"],
        },
    }
    return plan, configs


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    for run in plan["runs"]:
        write_config(output / run["config"], configs[run["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(path: Path, project_root: Path = ROOT) -> tuple[dict, str]:
    expected, _ = reviewed_plan(project_root)
    digest = canonical_digest(expected)
    plan = archived_json(path, digest)
    inventory = path.resolve().parent
    for run in plan["runs"]:
        config = (inventory / run["config"]).resolve()
        if not config.is_relative_to(inventory):
            raise ValueError(f"E2 config escapes the plan directory: {config}")
        archived_json(config, run["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(json.dumps({key: plan[key] for key in ("stage", "new_episodes", "reference_episodes")}))


if __name__ == "__main__":
    main()
