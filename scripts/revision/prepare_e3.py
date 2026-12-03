"""Materialize the locked Hopper E3 holdout plans from published evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prepare_dm4prime import p2a_reference
from prepare_e2 import (
    DECISION_SCENARIOS, EVAL_EPISODES, EVAL_SEED, P2A_EVIDENCE, P2A_EVIDENCE_SHA256,
    P2A_PLAN, P2A_PLAN_SHA256, REFERENCE_METHOD, SCENARIOS,
    archived_json, archived_method, canonical_digest, run_descriptor,
)
from prepare_t6 import method_settings, write_config


ROOT = Path(__file__).resolve().parents[2]
SERIES = "ablation_v2_e3_hopper"
HOLDOUT_SEEDS = (103, 104, 105)
SELECTION_SEEDS = (101, 102)
PREFLIGHT_SEED = 103
PREFLIGHT_SCENARIO = "fixed_delay_8"
H3_SCENARIOS = ("fixed_delay_8", "ood_support_shift")
LOCKED_TAU, LOCKED_ALPHA = 12, 0.9
P2A_METHODS = (REFERENCE_METHOD, "full_hazard", "full_legacy", "cadr_oracle_age", "direct")
P2A_ACK_MAP = "ack_map_hazard"
E2_SELECTION = Path("results/revision/E2/selection.json")
E2_SELECTION_SHA256 = "d896fbb9e14d1865358d94f6a052d31050d09e8ffe9ee51cfd813d8588c052be"
E2_PLAN = Path("results/revision/E2/plan/manifest.json")
E2_PLAN_SHA256 = "3bc591166eaabfc7d84ff7da0d41c82846facfd4ef9ff6ed44e7eb108f3eff2a"
E2_EVIDENCE = Path("results/revision/E2/manifest.json")
E2_EVIDENCE_SHA256 = "96fdca0a99c94a4d59adec6a3b4e2d8076fa480db3e5c97cf889c80862ed060d"


def e2_evidence(project_root: Path) -> tuple[dict, list[dict]]:
    selection = archived_json(project_root / E2_SELECTION, E2_SELECTION_SHA256)
    plan = archived_json(project_root / E2_PLAN, E2_PLAN_SHA256)
    evidence = archived_json(project_root / E2_EVIDENCE, E2_EVIDENCE_SHA256)
    tau, alpha = selection["selected"]["tau"], selection["selected"]["alpha"]
    if (
        (tau, alpha) != (LOCKED_TAU, LOCKED_ALPHA)
        or selection["training_seeds"] != list(SELECTION_SEEDS)
        or selection["decision_scenarios"] != list(DECISION_SCENARIOS)
        or selection["manifest_sha256"] != E2_PLAN_SHA256
        or evidence["stage"] != "e2" or evidence["status"] != "complete"
        or evidence["manifest_sha256"] != E2_PLAN_SHA256
        or evidence["p2a_plan_sha256"] != P2A_PLAN_SHA256
        or evidence["p2a_evidence_sha256"] != P2A_EVIDENCE_SHA256
        or evidence["execution_receipt_sha256"] != selection["execution_receipt_sha256"]
        or evidence["new_episodes"] != 5_280 or evidence["reference_episodes"] != 480
        or evidence["gpu"]["name"] != "Tesla T4"
    ):
        raise ValueError("published E2 evidence differs from the reviewed parameter lock")
    methods = {("upper_quantile", tau, alpha), ("full_hazard", tau, None), (P2A_ACK_MAP, tau, None)}
    public = {row["run_id"]: row for row in evidence["runs"]}
    references = []
    for item in plan["runs"]:
        method = (item["method_id"], item["tau"], item["alpha"])
        if item["seed"] not in SELECTION_SEEDS or method not in methods:
            continue
        row = public[item["run_id"]]
        file = E2_PLAN.parent / item["config"]
        config = archived_json(project_root / file, item["config_sha256"])
        if (
            row["training_seed"] != item["seed"]
            or (row["method_id"], row["tau"], row["alpha"]) != method
            or row["config_sha256"] != item["config_sha256"]
            or config["seed"] != item["seed"] or config["eval_seed"] != EVAL_SEED
            or config["eval_episodes"] != EVAL_EPISODES or item["scenarios"] != list(SCENARIOS)
        ):
            raise ValueError(f"published E2 diagnostic evidence differs for {item['run_id']}")
        references.append({
            **item, "config": file.as_posix(), "archive_config": (Path("CADR") / file).as_posix(),
            "summary": f"E2-run/{item['run_id']}/summary.json", "summary_sha256": row["summary_sha256"],
            "receipt": "E2-run/execution_receipt.json", "receipt_sha256": evidence["execution_receipt_sha256"],
            "git_commit": evidence["git_commit"], "source_tree_sha256": evidence["source_tree_sha256"],
            "gpu": evidence["gpu"], "package_versions": evidence["package_versions"],
        })
    expected = {(seed, *method) for seed in SELECTION_SEEDS for method in methods}
    observed = {(row["seed"], row["method_id"], row["tau"], row["alpha"]) for row in references}
    if observed != expected or len(references) != len(expected):
        raise ValueError("published E2 evidence lacks the six locked and mechanism runs")
    return {"tau": tau, "alpha": alpha, "sha256": E2_SELECTION_SHA256,
            "path": E2_SELECTION.as_posix()}, references


def locked_configs(template: dict, batch: dict, tau: int, alpha: float) -> list[tuple[str, dict, str, float | None]]:
    hazard, _ = archived_method(template, batch, "full_hazard")
    ack_map, _ = method_settings(template, "hopper", P2A_ACK_MAP)
    reference_tau = int(hazard["posterior_decay_time"])
    if reference_tau != 48 or ack_map["posterior_decay_time"] != reference_tau:
        raise ValueError("P2a E3 decomposition references must use decay 48")
    alpha_tag = f"a{alpha * 100:02.0f}"
    return [
        ("upper_quantile", dict(
            hazard, experiment_series=SERIES, age_decision_rule="upper_quantile", aggregation="action_mean",
            age_quantile=alpha, posterior_decay_time=float(tau), required_methods=[f"upper_quantile_{alpha_tag}"],
        ), f"tau{tau}_{alpha_tag}", alpha),
        (P2A_ACK_MAP, dict(ack_map, experiment_series=SERIES), f"tau{reference_tau}", None),
        ("full_hazard", dict(hazard, experiment_series=SERIES, posterior_decay_time=float(tau)), f"tau{tau}", None),
        (P2A_ACK_MAP, dict(ack_map, experiment_series=SERIES, posterior_decay_time=float(tau)), f"tau{tau}", None),
    ]


def reviewed_plan(project_root: Path) -> tuple[dict, dict[str, dict]]:
    selection, e2_references = e2_evidence(project_root)
    p2a = archived_json(project_root / P2A_PLAN, P2A_PLAN_SHA256)
    evidence = archived_json(project_root / P2A_EVIDENCE, P2A_EVIDENCE_SHA256)
    if evidence["plan_sha256"] != P2A_PLAN_SHA256 or evidence["verified_episodes"] != 13_200:
        raise ValueError("published P2a evidence has unexpected plan digest or coverage")
    batches = {row["training_seed"]: row for row in p2a["batches"] if row["task"] == "hopper"}
    public = {row["training_seed"]: row for row in evidence["batches"] if row["task"] == "hopper"}
    runs, configs, references = [], {}, []
    preflight = None
    for seed in (*SELECTION_SEEDS, *HOLDOUT_SEEDS):
        batch = batches[seed]
        template = archived_json(project_root / batch["source_config"], batch["source_config_sha256"])
        methods = (*P2A_METHODS, P2A_ACK_MAP) if seed in SELECTION_SEEDS else P2A_METHODS
        for method in methods:
            config, descriptor = archived_method(template, batch, method)
            pin = p2a_reference(batch, descriptor, config, public[seed])
            references.append({**pin, "tau": int(config["posterior_decay_time"]), "alpha": None})
            if seed == PREFLIGHT_SEED and method == REFERENCE_METHOD:
                run_id = f"hopper_seed{seed}_{method}_preflight"
                scene_config = [scene for scene in config["scenarios"] if scene["name"] == PREFLIGHT_SCENARIO]
                if len(scene_config) != 1:
                    raise ValueError("missing exact E3 preflight scene in the archived baseline")
                config = dict(config, scenarios=scene_config)
                preflight = run_descriptor(batch, config, method, run_id)
                configs[run_id] = config
        if seed in HOLDOUT_SEEDS:
            for method, config, variant, alpha in locked_configs(template, batch, selection["tau"], selection["alpha"]):
                run_id = f"hopper_seed{seed}_{method}_{variant}"
                runs.append(run_descriptor(batch, config, method, run_id, alpha))
                configs[run_id] = config
    if preflight is None or len(runs) != 12:
        raise ValueError("the archive lacks the exact E3 worklist")
    if any(row[key] != references[0][key]
           for row in [*references, *e2_references] for key in ("gpu", "package_versions")):
        raise ValueError("published E2 and P2a references use different hardware or software")
    per_run = len(SCENARIOS) * EVAL_EPISODES
    return {
        "schema_version": 1, "stage": "e3", "selection": selection,
        "p2a_plan_sha256": P2A_PLAN_SHA256, "p2a_evidence_sha256": P2A_EVIDENCE_SHA256,
        "e2_plan_sha256": E2_PLAN_SHA256, "e2_evidence_sha256": E2_EVIDENCE_SHA256,
        "holdout_seeds": list(HOLDOUT_SEEDS), "selection_seeds": list(SELECTION_SEEDS),
        "scenarios": list(SCENARIOS), "decision_scenarios": list(DECISION_SCENARIOS),
        "h3_scenarios": list(H3_SCENARIOS), "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES,
        "new_episodes": len(runs) * per_run, "reference_episodes": (len(references) + len(e2_references)) * per_run,
        "p2a_reference_episodes": len(references) * per_run, "e2_reference_episodes": len(e2_references) * per_run,
        "preflight_episodes": EVAL_EPISODES, "runs": runs, "references": references,
        "e2_references": e2_references, "preflight": preflight,
    }, configs


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    for run in [*plan["runs"], plan["preflight"]]:
        write_config(output / run["config"], configs[run["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(path: Path, project_root: Path = ROOT) -> tuple[dict, str]:
    expected, _ = reviewed_plan(project_root)
    digest = canonical_digest(expected)
    plan = archived_json(path, digest)
    inventory = path.resolve().parent
    for run in [*plan["runs"], plan["preflight"]]:
        config = (inventory / run["config"]).resolve()
        if not config.is_relative_to(inventory):
            raise ValueError(f"E3 config escapes the plan directory: {config}")
        archived_json(config, run["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(json.dumps({key: plan[key] for key in ("stage", "new_episodes", "reference_episodes", "preflight_episodes")}))


if __name__ == "__main__":
    main()
