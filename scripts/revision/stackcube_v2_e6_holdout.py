"""Prepare, run, or summarize the independently locked StackCube E6 holdout."""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np

from aggregate_e4 import DP_FIELDS, OCCUPANCY, POST_CHANGE, absolute_row
from aggregate_e6 import summarize
from aggregate_t6 import BOOTSTRAP_SEED, RESAMPLES, load_json, relative_file, write_csv
from prepare_e2 import P2A_EVIDENCE_SHA256, P2A_PLAN_SHA256, canonical_digest
from prepare_e4 import CLEAN, descriptor, formal_config, frozen_assets, hardware_gates
from prepare_e6 import load_reviewed_json
import prepare_stackcube_v2_e6 as calibration
from prepare_t6 import write_config
from retrain_stackcube_dynamics import load_reviewed_checkpoints, verify_candidate
from run_e4 import (
    GPU_FIELDS, bind_inputs, exact_fields, frozen_runtime, git_commit, record_run, require_exact, save_run,
    verified_config, verify_hardware, verify_repeats,
)
from run_stackcube_v2_e6 import checked_result, evaluate, official_source, verify_profile
from run_t6_batch import (
    evaluator_environment, gpu_fingerprint, lock_batch, output_path, runtime_versions, sha256,
    source_fingerprint, write_receipt,
)


ROOT, TASK, SESSION = calibration.ROOT, calibration.TASK, calibration.SESSION
STAGE = "stackcube_v2_e6_holdout"
SERIES = "formal_v2_e6_holdout_stackcube"
SEEDS, EVAL_SEED, EPISODES = (103, 104, 105), 61_000_007, 20
PRIORITY = ("markov_switching", "ood_changepoint", "ood_drifting")
SCENARIOS = (CLEAN, *PRIORITY)
DIRECT, ORDER = "direct", "in_order_age"
HAZARD_24, HAZARD_12 = "full_hazard_24", "full_hazard_12"
FIXED, CALIBRATED = "upper_quantile_090", "upper_quantile_calibrated"
METHODS = (CALIBRATED, FIXED, HAZARD_12, HAZARD_24, ORDER, DIRECT)
MARGIN_PP = 3.0
CALIBRATION_LOCK_PATH = Path("results/revision/StackCube_v2/e6/calibration/review_lock.json")
CALIBRATION_LOCK_SHA256 = "2648e77cae73bb7f2cbf107e7e8b00e3855a6d278a0754f6935d3d8d89602600"
TEMPLATE_SHA256 = {
    103: "9919bc40de42b68e0a83f4e2e7aa7e48b41b9764f0e945d343a818554fd6ba94",
    104: "9350ee68e7729079d2e69ed543b5e5104c948f88ec5ec9cfc68c6c58a3ea1364",
    105: "a1504892b3398fdf1a6d0082d097d982bb3f123de20dacb24f2b8c2c0a47a5a9",
}
SOURCE_KEYS = ("manifest_sha256", "execution_receipt_sha256", "retrain_lock_sha256",
               "git_commit", "source_tree_sha256", "alpha")


def grid_alpha(value: object) -> float:
    try:
        if type(value) not in (float, int):
            raise ValueError("expected numeric alpha")
        alpha = Decimal(str(value))
        if not alpha.is_finite() or not Decimal("0.10") <= alpha <= Decimal("0.95") or alpha % Decimal("0.05"):
            raise ValueError("alpha is outside the registered grid")
    except (ValueError, InvalidOperation) as error:
        raise ValueError("StackCube E6 alpha must lie on the registered 0.05 grid") from error
    return float(alpha)


def read_calibration_lock(project_root: Path, lock_path: Path | None = None) -> dict:
    if CALIBRATION_LOCK_SHA256 is None or calibration.RETRAIN_LOCK_SHA256 is None:
        raise ValueError("StackCube E6 holdout requires separately pinned Claude retrain and calibration review locks")
    path = lock_path or project_root / CALIBRATION_LOCK_PATH
    lock = load_reviewed_json(path, CALIBRATION_LOCK_SHA256)
    report = load_reviewed_json(path.with_name("calibration.json"), lock["calibration_sha256"])
    if (
        lock["schema_version"] != 1 or lock["stage"] != calibration.STAGE
        or lock["status"] != "reviewed" or lock["reviewed_by"] != "Claude"
        or report["schema_version"] != 1 or report["stage"] != calibration.STAGE or report["status"] != "complete"
        or report["new_episodes"] != calibration.NEW_EPISODES or report["eval_seed"] != calibration.EVAL_SEED
        or report["training_seeds"] != list(calibration.SEEDS) or report["scenarios"] != list(calibration.SCENARIOS)
        or (report["endpoint"], report["unit"]) != (OCCUPANCY, "pp")
        or lock["retrain_lock_sha256"] != calibration.RETRAIN_LOCK_SHA256
        or any(lock[key] != report[key] for key in SOURCE_KEYS)
        or not re.fullmatch(r"[0-9a-f]{40}", lock["git_commit"])
        or any(not re.fullmatch(r"[0-9a-f]{64}", lock[key]) for key in (
            "manifest_sha256", "execution_receipt_sha256", "source_tree_sha256",
        ))
    ):
        raise ValueError("StackCube E6 holdout calibration lock and report provenance disagree")
    plan, _ = calibration.reviewed_plan(project_root)
    if canonical_digest(plan) != lock["manifest_sha256"]:
        raise ValueError("StackCube E6 holdout calibration lock differs from the exact reviewed calibration plan")
    return {"sha256": CALIBRATION_LOCK_SHA256, "calibration_sha256": lock["calibration_sha256"],
            **{key: lock[key] for key in SOURCE_KEYS}, "alpha": grid_alpha(lock["alpha"])}


def build_plan(project_root: Path, checkpoints: dict, candidate: dict, lock: dict) -> tuple[dict, dict]:
    alpha = grid_alpha(lock["alpha"])
    aliases = {CALIBRATED: FIXED} if alpha == 0.90 else {}
    methods = tuple(method for method in METHODS if method not in aliases)
    weights, _ = frozen_assets(project_root)
    gates, gate_configs = hardware_gates(project_root)
    hardware = gates[SESSION]
    configs = {hardware["run_id"]: gate_configs[hardware["run_id"]]}
    templates = {}
    for seed in SEEDS:
        path = project_root / "configs" / f"generated_formal_v1_stackcube_synthetic_seed{seed}.json"
        template = json.loads(path.read_bytes())
        if canonical_digest(template) != TEMPLATE_SHA256[seed] or template["dataset_path"] != candidate["hdf5"]["path"]:
            raise ValueError(f"StackCube E6 holdout v1 template changed: {path.name}")
        templates[seed] = template
    runs = []
    for scenario_group in ((CLEAN,), PRIORITY):
        for seed in SEEDS:
            template = templates[seed]
            policy = f"runs/formal_v1_dp_stackcube_seed{seed}/checkpoints/best_eval_success_once.pt"
            inputs = [
                {"role": "policy", **weights[policy]}, {"role": "dynamics", **checkpoints[seed]},
                {"role": "dataset", **candidate["hdf5"]}, {"role": "dataset_metadata", **candidate["metadata"]},
            ]
            for method in (DIRECT, *(name for name in methods if name != DIRECT)):
                if method == DIRECT and scenario_group != (CLEAN,):
                    continue
                arm_alpha = {FIXED: 0.90, CALIBRATED: alpha}.get(method)
                tau = 12 if method == HAZARD_12 or arm_alpha is not None else 24
                base = "upper_quantile" if arm_alpha is not None else (
                    "full_hazard" if method in (HAZARD_12, HAZARD_24) else method
                )
                config = formal_config(template, TASK, base, scenario_group, EPISODES,
                                       {"tau": tau, "alpha": arm_alpha}, success_steps=True)
                config.update(experiment_series=SERIES, eval_seed=EVAL_SEED, posterior_decay_time=float(tau))
                partition = "clean" if scenario_group == (CLEAN,) else "delayed"
                run_id = f"{TASK}_seed{seed}_{method}_{partition}"
                configs[run_id] = config
                runs.append(descriptor(TASK, SESSION, run_id, method, config, inputs, arm_alpha))
    first = next(item for item in runs if item["seed"] == SEEDS[0] and item["method_id"] == DIRECT)
    repeat_id = f"{first['run_id']}_task_preflight"
    repeat_config = dict(configs[first["run_id"]], eval_episodes=2)
    configs[repeat_id] = repeat_config
    repeat = descriptor(TASK, SESSION, repeat_id, DIRECT, repeat_config, first["inputs"])
    episodes = sum(len(item["scenarios"]) * item["eval_episodes"] for item in runs)
    if episodes != 1260 - 240 * len(aliases):
        raise ValueError("StackCube E6 holdout scenario grid is incomplete")
    return {
        "schema_version": 1, "stage": STAGE, "seeds": list(SEEDS), "scenarios": list(SCENARIOS),
        "eval_seed": EVAL_SEED, "eval_episodes": EPISODES, "new_episodes": episodes, "alpha": alpha,
        "methods": list(methods), "aliases": aliases, "retrain_lock_sha256": lock["retrain_lock_sha256"],
        "calibration_lock": lock, "candidate": candidate, "p2a_plan_sha256": P2A_PLAN_SHA256,
        "p2a_evidence_sha256": P2A_EVIDENCE_SHA256,
        "tasks": {TASK: {"session": SESSION, "primary_metric": OCCUPANCY}},
        "hardware_gates": {SESSION: hardware}, "repeat_gates": {TASK: repeat}, "runs": runs,
    }, configs


def reviewed_plan(project_root: Path, lock_path: Path | None = None) -> tuple[dict, dict]:
    lock = read_calibration_lock(project_root, lock_path)
    checkpoints = load_reviewed_checkpoints(project_root, lock["retrain_lock_sha256"])
    return build_plan(project_root, checkpoints, verify_candidate(project_root), lock)


def prepare(project_root: Path, output: Path, lock_path: Path | None = None) -> dict:
    plan, configs = reviewed_plan(project_root, lock_path)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("StackCube E6 holdout plan output must be a new or empty directory")
    for item in calibration.plan_items(plan):
        write_config(output / item["config"], configs[item["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(manifest: Path, project_root: Path, lock_path: Path | None = None) -> tuple[dict, str]:
    expected, _ = reviewed_plan(project_root, lock_path)
    plan, digest = load_json(manifest, canonical_digest(expected))
    for item in calibration.plan_items(plan):
        load_json(relative_file(manifest.resolve().parent, item["config"]), item["config_sha256"])
    return plan, digest


def record_outcomes(outcomes: dict, item: dict, rows: dict) -> None:
    for scene, row in rows.items():
        key = (item["seed"], item["method_id"], scene)
        if key in outcomes:
            raise ValueError(f"Duplicate StackCube E6 holdout cell: {key}")
        outcomes[key] = row


def verify_success_traces(item: dict, config: dict, rows: dict) -> None:
    """Check that the recorded episode metrics represent the executed success flags."""
    if not item["record_success_steps"]:
        return
    from dt_corl_delay.delayed_eval import _episode_success_summary

    scenarios = {scenario["name"]: scenario for scenario in config["scenarios"]}
    fields = {"successes": "once", "successes_at_end": "at_end", "success_occupancies": "occupancy"}
    for scene, row in rows.items():
        context = f"{item['run_id']}/{scene}"
        history = row.get("episode_success_steps")
        lengths = row["episode_lengths"]
        if not isinstance(history, list) or len(history) != len(lengths) or any(
            not isinstance(steps, list) or len(steps) != length
            or any(type(step) is not bool for step in steps)
            for steps, length in zip(history, lengths, strict=True)
        ):
            raise ValueError(f"Missing or invalid StackCube E6 holdout success flags: {context}")
        summaries = [_episode_success_summary(list(enumerate(steps)), scenarios[scene]) for steps in history]
        for field, metric in fields.items():
            if row.get(field) != [summary[metric] for summary in summaries]:
                raise ValueError(f"StackCube E6 holdout {field} differs from step records: {context}")
        # The evaluator omits post-change values for episodes that end before
        # the first post-change decision. Keep the remaining values in order.
        post_change = [summary["post_change_occupancy"] for summary in summaries if "post_change_occupancy" in summary]
        recorded = row.get("post_change_success_occupancies", [])
        if recorded != post_change or any(type(value) not in (int, float) for value in recorded):
            raise ValueError(f"StackCube E6 holdout post-change occupancy differs from step records: {context}")


def clean_gates(plan: dict, outcomes: dict) -> dict:
    records = {}
    for seed in SEEDS:
        direct = outcomes[seed, DIRECT, CLEAN]
        actual = plan["aliases"].get(CALIBRATED, CALIBRATED)
        flags = exact_fields(direct, outcomes[seed, actual, CLEAN], EPISODES, dp=True, steps=True)
        require_exact(flags, f"StackCube E6 holdout clean gate for {CALIBRATED} seed {seed}")
        records[str(seed)] = flags
    return records


def run_holdout(args: argparse.Namespace) -> Path:
    plan, digest = load_plan(args.manifest, args.project_root, args.calibration_lock)
    identity = {
        "session": SESSION, "manifest_sha256": digest,
        "retrain_lock_sha256": plan["retrain_lock_sha256"], "calibration_lock_sha256": plan["calibration_lock"]["sha256"],
        "git_commit": git_commit(args.project_root), "source_tree_sha256": source_fingerprint(args.project_root),
        "gpu": gpu_fingerprint(), "package_versions": runtime_versions(args.python),
        "official_maniskill_source": official_source(args.maniskill_root),
    }
    verify_profile(plan, identity)
    if identity["source_tree_sha256"] != plan["calibration_lock"]["source_tree_sha256"]:
        raise ValueError("StackCube E6 holdout must use the reviewed calibration evaluator source")
    inputs = bind_inputs(args.project_root, calibration.plan_items(plan))
    root = args.outputs
    root.mkdir(parents=True, exist_ok=True)
    path = output_path(root, "execution_receipt.json")
    receipt = {"schema_version": 1, "stage": STAGE, "identity": identity, "runs": {}}
    outcomes = {}
    with lock_batch(root) as lock_fd:
        if path.exists():
            raise ValueError("Existing StackCube E6 holdout needs inspection before another launch")
        try:
            env = evaluator_environment(root, args.project_root)

            def run(item, section):
                directory = output_path(root, section)
                directory.mkdir(exist_ok=True)
                base_id = item["run_id"].split("_repeat_")[0]
                rows, checksum = evaluate(args, item, identity, directory, inputs[base_id], lock_fd, env)
                if item["record_success_steps"]:
                    _, config = verified_config(args.manifest.parent, item)
                    verify_success_traces(item, config, rows)
                return rows, checksum

            def phase(name):
                receipt["phase"] = name
                write_receipt(path, receipt)

            def run_items(clean):
                for item in plan["runs"]:
                    if (item["scenarios"] == [CLEAN]) != clean:
                        continue
                    record_run(path, receipt, item)
                    rows, checksum = run(item, "formal")
                    record_outcomes(outcomes, item, rows)
                    save_run(receipt, item, checksum)
                    write_receipt(path, receipt)

            phase("hardware_preflight")
            receipt["hardware_preflight"] = verify_hardware(run, plan, SESSION, args.manifest, args.reference)
            phase("task_preflight")
            receipt["task_preflights"] = verify_repeats(run, plan, SESSION)
            phase("clean_gate")
            run_items(clean=True)
            receipt["clean_checks"] = clean_gates(plan, outcomes)
            phase("evaluating")
            run_items(clean=False)
            frozen_runtime(args, identity)
            if (
                official_source(args.maniskill_root) != identity["official_maniskill_source"]
                or load_plan(args.manifest, args.project_root, args.calibration_lock)[1] != digest
                or sum(row["episodes"] for row in outcomes.values()) != plan["new_episodes"]
            ):
                raise ValueError("StackCube E6 holdout inputs, source, or coverage changed")
            bind_inputs(args.project_root, calibration.plan_items(plan))
            receipt.pop("active_run", None)
            receipt["phase"] = "complete"
        except BaseException as error:
            receipt.update(phase="failed", failed_phase=receipt.get("phase"), error=f"{type(error).__name__}: {error}")
            raise
        finally:
            write_receipt(path, receipt)
    return path


def verify_session(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    plan, digest = load_plan(args.manifest, args.project_root, args.calibration_lock)
    receipt, receipt_sha = load_json(output_path(args.outputs, "execution_receipt.json"))
    identity = receipt["identity"]
    if (
        receipt["schema_version"] != 1 or receipt["stage"] != STAGE or receipt["phase"] != "complete"
        or identity["session"] != SESSION or identity["manifest_sha256"] != digest
        or identity["git_commit"] != git_commit(args.project_root)
        or identity["source_tree_sha256"] != source_fingerprint(args.project_root)
        or identity["source_tree_sha256"] != plan["calibration_lock"]["source_tree_sha256"]
        or identity["retrain_lock_sha256"] != plan["retrain_lock_sha256"]
        or identity["calibration_lock_sha256"] != plan["calibration_lock"]["sha256"]
        or set(receipt["runs"]) != {item["run_id"] for item in plan["runs"]}
    ):
        raise ValueError("StackCube E6 holdout receipt differs from the reviewed locks, source or worklist")
    verify_profile(plan, identity)

    def load(item, section, digest=None):
        _, config = verified_config(args.manifest.parent, item)
        directory = output_path(output_path(args.outputs, section), item["run_id"])
        rows, checksum = checked_result(directory, item, config, identity, digest=digest)
        verify_success_traces(item, config, rows)
        return rows, checksum

    if verify_hardware(load, plan, SESSION, args.manifest, args.reference) != receipt["hardware_preflight"]:
        raise ValueError("StackCube E6 holdout hardware preflight receipt differs")
    if verify_repeats(load, plan, SESSION) != receipt["task_preflights"]:
        raise ValueError("StackCube E6 holdout task preflight receipt differs")
    outcomes = {}
    for item in plan["runs"]:
        saved = receipt["runs"][item["run_id"]]
        if saved["episodes"] != item["eval_episodes"] * len(item["scenarios"]):
            raise ValueError(f"StackCube E6 holdout receipt episode count differs: {item['run_id']}")
        rows, _ = load(item, "formal", saved["summary_sha256"])
        record_outcomes(outcomes, item, rows)
    if clean_gates(plan, outcomes) != receipt["clean_checks"]:
        raise ValueError("StackCube E6 holdout clean gate differs from its receipt")
    evidence = {key: identity[key] for key in (
        "manifest_sha256", "calibration_lock_sha256", "retrain_lock_sha256", "git_commit",
        "source_tree_sha256", "package_versions", "official_maniskill_source",
    )}
    evidence.update(execution_receipt_sha256=receipt_sha, gpu={key: identity["gpu"][key] for key in GPU_FIELDS},
                    hardware_preflight=receipt["hardware_preflight"], task_preflights=receipt["task_preflights"],
                    clean_checks=receipt["clean_checks"])
    return plan, outcomes, evidence


def analyze(plan: dict, outcomes: dict) -> tuple[dict, dict]:
    expected = {(item["seed"], item["method_id"], scene): item
                for item in plan["runs"] for scene in item["scenarios"]}
    registered = {(seed, method, scene) for seed in SEEDS for method in METHODS if method not in plan["aliases"]
                  for scene in SCENARIOS if method != DIRECT or scene == CLEAN}
    if (
        set(expected) != registered or set(outcomes) != registered
        or sum(len(item["scenarios"]) for item in plan["runs"]) != len(registered)
        or len(registered) * EPISODES != plan["new_episodes"]
    ):
        raise ValueError("StackCube E6 holdout does not cover the preregistered matrix exactly once")
    for cell, item in expected.items():
        metrics = outcomes[cell]
        if (
            item["eval_episodes"] != EPISODES or item["eval_seed"] != EVAL_SEED
            or metrics["episodes"] != EPISODES or metrics["scenario"] != cell[-1]
            or metrics["method"] != item["evaluator_method"] or metrics["privileged_selected_age"] is not False
            or metrics["episode_seeds"] != [EVAL_SEED + 100_003 * index for index in range(EPISODES)]
        ):
            raise ValueError(f"StackCube E6 holdout episode identity differs: {cell}")
    gates = clean_gates(plan, outcomes)
    tables = {"absolute": [], "paired": [], "pooled": []}
    differences, per_scene = {}, {}
    for scene in SCENARIOS:
        scoped = tuple(method for method in METHODS if scene == CLEAN or method != DIRECT)
        endpoints = {key: name for key, name in DP_FIELDS.items() if key != POST_CHANGE or scene == "ood_changepoint"}
        vectors = {}
        for method in scoped:
            actual = plan["aliases"].get(method, method)
            rows = [outcomes[seed, actual, scene] for seed in SEEDS]
            for endpoint, field in endpoints.items():
                values = [np.asarray(row.get(field, []), dtype=np.float64) for row in rows]
                for array in values:
                    valid_count = array.size <= EPISODES if endpoint == POST_CHANGE else array.size == EPISODES
                    if (
                        array.ndim != 1 or not valid_count or not np.isfinite(array).all()
                        or not np.all((0 <= array) & (array <= 1))
                        or (endpoint in ("success_once_rate", "success_at_end_rate") and not np.isin(array, (0, 1)).all())
                    ):
                        raise ValueError(f"Invalid StackCube E6 holdout {endpoint}: {method}/{scene}")
                vectors[method, endpoint] = [array * 100 for array in values]
                tables["absolute"].append({
                    **absolute_row(TASK, scene, method, endpoint, vectors[method, endpoint], EPISODES),
                    "executed_method": actual,
                })

        for method, baseline in combinations(scoped, 2):
            for endpoint in endpoints:
                left, right = vectors[method, endpoint], vectors[baseline, endpoint]
                common = {"task": TASK, "scenario": scene, "method": method, "baseline": baseline,
                          "endpoint": endpoint, "unit": "pp", "seed_count": len(SEEDS),
                          "episodes_per_seed": EPISODES}
                if any(len(vector) != EPISODES for vector in (*left, *right)):
                    tables["paired"].append({**common, "coverage": "paired_unavailable_incomplete_post_change",
                                             "method_episodes_observed": sum(map(len, left)),
                                             "baseline_episodes_observed": sum(map(len, right))})
                    continue
                delta = np.stack(left) - np.stack(right)
                interval = summarize(delta)
                tables["paired"].append({
                    **common, "coverage": "complete", **interval,
                    **{f"seed_{seed}_mean": float(vector.mean()) for seed, vector in zip(SEEDS, delta, strict=True)},
                })
                if endpoint == OCCUPANCY:
                    differences[scene, method, baseline] = delta
                    per_scene[scene, method, baseline] = interval

    pooled = {}
    for method, baseline in combinations(METHODS[:-1], 2):
        interval = summarize(np.mean([differences[scene, method, baseline] for scene in PRIORITY], axis=0))
        pooled[method, baseline] = interval
        tables["pooled"].append({
            "task": TASK, "method": method, "baseline": baseline, "endpoint": OCCUPANCY, "unit": "pp",
            "scenarios": "|".join(PRIORITY), "scenario_weight": 1 / len(PRIORITY), "seed_count": len(SEEDS),
            "episodes_per_seed": EPISODES, **interval,
        })

    harm = {scene: per_scene[scene, CALIBRATED, ORDER] for scene in SCENARIOS}
    harmful = [scene for scene, contrast in harm.items() if contrast["ci95_high"] < -MARGIN_PP]
    fixed = pooled[CALIBRATED, FIXED]
    legacy = pooled[CALIBRATED, HAZARD_24]
    same = plan["aliases"].get(CALIBRATED) == FIXED
    h1_conditions = {
        "clean_bitwise_gate": bool(gates), "no_harm_all_four_scenarios": not harmful,
        "noninferior_to_fixed_090": fixed["ci95_low"] >= -MARGIN_PP,
        "superior_to_full_hazard_24": legacy["ci95_low"] > 0,
    }
    return tables, {
        "alpha": plan["alpha"], "upper_quantile_aliases": plan["aliases"], "margin_pp": MARGIN_PP,
        "clean_checks": gates, "harm_scenarios": harmful, "per_scenario_safety": harm,
        "calibrated_minus_fixed_090": fixed, "calibrated_minus_full_hazard_24": legacy,
        "SC-E6-H1": {"passed": all(h1_conditions.values()), "conditions": h1_conditions},
        "SC-E6-H2": {"passed": None if same else fixed["ci95_low"] > 0,
                     "status": "equal_to_fixed_090" if same else "tested"},
    }


def aggregate(plan: dict, outcomes: dict, evidence: dict, output: Path) -> dict:
    tables, analysis = analyze(plan, outcomes)
    decision = {"schema_version": 1, "stage": STAGE, "new_episodes": plan["new_episodes"],
                "training_seeds": list(SEEDS), "eval_seed": EVAL_SEED, "endpoint": OCCUPANCY, "unit": "pp", **analysis}
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    write_config(output / "decision.json", decision)
    h2 = analysis["SC-E6-H2"]
    h2_report = ("SC-E6-H2 is untested because the calibrated method equals the fixed 0.90 method."
                 if h2["passed"] is None else f"SC-E6-H2 passed: {h2['passed']}.")
    report = [
        "# StackCube E6 holdout", "",
        f"Verified {plan['new_episodes']} episodes at the independently locked α̂ = {plan['alpha']:.2f}.",
        f"SC-E6-H1 passed: {analysis['SC-E6-H1']['passed']}.",
        h2_report, "",
        "Adverse effects were checked on all four scenarios. Pooled contrasts use the three delayed scenarios",
        "with equal weights and keep the paired evaluation-seed blocks intact.", "",
    ]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8", newline="\n")
    files = ["decision.json", "report.md", *(f"{name}.csv" for name in tables)]
    write_config(output / "manifest.json", {
        "schema_version": 1, "stage": STAGE, "status": "complete", "new_episodes": plan["new_episodes"],
        **evidence, "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES,
                                 "unit": "training_seed_then_episode_pair"},
        "files": {name: sha256(output / name) for name in files},
    })
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("prepare")
    run = commands.add_parser("run")
    summarize_cmd = commands.add_parser("aggregate")
    for command in (plan, run, summarize_cmd):
        command.add_argument("--project-root", type=Path, default=ROOT)
        command.add_argument("--calibration-lock", type=Path)
    for command in (plan, summarize_cmd):
        command.add_argument("--output", type=Path, required=True)
    for command in (run, summarize_cmd):
        for name in ("manifest", "reference", "outputs"):
            command.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--python", type=Path, required=True)
    run.add_argument("--maniskill-root", type=Path, required=True)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.absolute() if name == "python" else value.resolve())
    if args.command == "prepare":
        prepared = prepare(args.project_root, args.output, args.calibration_lock)
        print(json.dumps({"stage": STAGE, "new_episodes": prepared["new_episodes"],
                          "manifest_sha256": canonical_digest(prepared)}, sort_keys=True))
    elif args.command == "run":
        print(run_holdout(args))
    else:
        plan, outcomes, evidence = verify_session(args)
        aggregate(plan, outcomes, evidence, args.output)


if __name__ == "__main__":
    main()
