import importlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("aggregate_e4")


@pytest.fixture
def plan(module):
    iql = ["drifting_to_long_delay", "markov_switching", "ood_support_shift", "ood_changepoint"]
    dp = ["markov_switching", "ood_changepoint", "ood_drifting"]
    methods = [module.DIRECT, module.LEGACY, module.ORDER, module.UPPER, module.ORACLE]
    tasks = {}
    for task, scenes, priority in (
        ("walker2d", [module.CLEAN, "fixed_delay_8", "iid_in_support", "changepoint_in_support", *iql], iql),
        ("halfcheetah", [module.CLEAN, *iql], iql),
        ("stackcube", [module.CLEAN, "fixed_delay_4", *dp], dp),
    ):
        scenario_methods = dict.fromkeys(scenes, methods)
        if task == module.STACK:
            scenario_methods[module.CLEAN] = [module.DIRECT, module.UPPER]
        tasks[task] = {
            "scenarios": scenes, "decision_scenarios": priority,
            "eval_episodes": 2, "eval_seed": 1234, "methods": methods,
            "primary_metric": module.OCCUPANCY if task == module.STACK else module.RAW,
            "scenario_methods": scenario_methods,
        }
    return {"seeds": [101, 102, 103, 104, 105], "tasks": tasks, "runs": []}


def decision_inputs(module, plan):
    return {
        "scenario_contrasts": {
            (task, scene, method, baseline): {"ci97_5_low": 0.0, "ci95_low": 0.0, "ci95_high": 10.0}
            for task, settings in plan["tasks"].items()
            for scene, methods in settings["scenario_methods"].items()
            for method, baseline in module.CONTRASTS if method in methods and baseline in methods
        },
        "task_summaries": {
            task: {
                "clean_mean": 4000.0,
                "pooled": {module.LEGACY: {"ci95_high": 0.0}, module.ORDER: {"mean": 70.0}},
            }
            for task in plan["tasks"]
        },
    }


def test_holm_ruger_uses_97_5_then_95_only_if_first_step_passes(module, plan):
    stats = decision_inputs(module, plan)["scenario_contrasts"]
    walker, stack = module.MAIN_TASKS
    for task in module.MAIN_TASKS:
        for scene in plan["tasks"][task]["decision_scenarios"][:2]:
            stats[task, scene, module.UPPER, module.ORDER]["ci95_low"] = 1.0
    rules = module.holm_ruger(plan["tasks"], stats, True)
    assert not rules["passed"]
    assert all(not item["step_2_tested"] for item in rules["tasks"].values())

    for scene in plan["tasks"][walker]["decision_scenarios"][:2]:
        stats[walker, scene, module.UPPER, module.ORDER]["ci97_5_low"] = 1.0
    rules = module.holm_ruger(plan["tasks"], stats, True)
    assert rules["tasks"][walker]["step_1_passed"] and not rules["tasks"][walker]["step_2_tested"]
    assert rules["tasks"][stack]["step_2_tested"] and rules["tasks"][stack]["step_2_passed"]
    assert all(item["confirmed"] for item in rules["tasks"].values())
    blocked = module.holm_ruger(plan["tasks"], stats, False)
    assert not blocked["passed"] and not any(item["confirmed"] for item in blocked["tasks"].values())


def test_harm_and_legacy_failure_use_strict_upper_bound_and_clean_scope(module, plan):
    stats = decision_inputs(module, plan)
    fixed = stats["scenario_contrasts"]["walker2d", "fixed_delay_8", module.UPPER, module.ORDER]
    hopper = {"raw_gain": 262.07, "clean_return": 3387.05, "relative_gain_pct": 7.74}
    fixed["ci95_high"] = -120.0
    decision = module.assess_decision(plan, stats, hopper)
    failure = decision["failure_conditions"]
    assert failure["walker2d"]["harm_margin"] == 120.0
    assert not failure["walker2d"]["F1"] and not failure["walker2d"]["F2"]
    assert failure[module.STACK]["unmeasured_in_order_scenarios"] == [module.CLEAN]
    assert len(failure[module.STACK]["scenarios_tested_for_F1"]) == 4
    assert failure[module.STACK]["clean_direct_bitwise_equal"]

    fixed["ci95_high"] = -120.01
    stats["task_summaries"][module.STACK]["pooled"][module.LEGACY]["ci95_high"] = -0.001
    decision = module.assess_decision(plan, stats, hopper)
    failure = decision["failure_conditions"]
    assert failure["walker2d"]["F1"] and not decision["H1"]["safety_gate_passed"]
    assert failure["walker2d"]["harm_scenarios"] == ["fixed_delay_8"]
    assert failure[module.STACK]["F2"] and failure[module.STACK]["transfer_failure"]


def test_secondary_decisions_and_normalized_prediction_are_separate(module, plan):
    stats = decision_inputs(module, plan)
    for task, baseline, positive in (
        ("walker2d", module.LEGACY, 3),
        (module.STACK, module.LEGACY, 2),
        (module.HALF, module.DIRECT, 3),
    ):
        for scene in plan["tasks"][task]["decision_scenarios"][:positive]:
            stats["scenario_contrasts"][task, scene, module.UPPER, baseline]["ci95_low"] = 1.0
    stats["task_summaries"][module.HALF]["clean_mean"] = 6000.0
    stats["task_summaries"][module.HALF]["pooled"][module.ORDER]["mean"] = 100.0
    hopper = module.hopper_reference(ROOT, plan["tasks"][module.HALF]["decision_scenarios"])
    assert hopper["raw_gain"] == pytest.approx(262.0748382275)
    assert hopper["relative_gain_pct"] == pytest.approx(7.74, abs=0.005)
    decision = module.assess_decision(plan, stats, hopper)
    assert not decision["H1"]["passed"]
    assert all(item["passed"] for item in decision["H2"].values())
    assert decision["H3"]["safety_and_direct_superiority_passed"]
    assert decision["H3"]["normalized_prediction_supported"]
    assert not decision["H3"]["raw_direction_agrees"]


def test_case_d_uses_the_original_stackcube_first_step_and_halfcheetah_f2(module, plan):
    stats = decision_inputs(module, plan)
    for scene in plan["tasks"][module.STACK]["decision_scenarios"][:2]:
        stats["scenario_contrasts"][module.STACK, scene, module.UPPER, module.ORDER].update(
            ci97_5_low=1.0, ci95_low=1.0,
        )
    stats["task_summaries"][module.HALF]["pooled"][module.LEGACY]["ci95_high"] = -1.0
    hopper = {"raw_gain": 262.0, "clean_return": 3387.0, "relative_gain_pct": 7.74}
    decision = module.assess_decision(plan, stats, hopper)
    assert decision["writeup_case"] == "D"
    assert decision["H1"]["passed"] and decision["H1"]["tasks"][module.STACK]["step_1_passed"]
    assert decision["transfer_classification"] == {"walker2d": "safe_parity", "stackcube": "positive_transfer"}
    assert decision["failure_conditions"][module.HALF]["F2"]

    stats["task_summaries"][module.STACK]["pooled"][module.LEGACY]["ci95_high"] = -1.0
    changed = module.assess_decision(plan, stats, hopper)
    assert changed["writeup_case"] == "C_complete"
    assert changed["H1"] == decision["H1"]  # F2 is not part of the locked H1 test.
    assert changed["transfer_classification"][module.STACK] == "transfer_failed"


@pytest.mark.parametrize("stack_harm", [False, True])
def test_case_c_complete_reports_walker_safe_parity(module, plan, stack_harm):
    stats = decision_inputs(module, plan)
    if stack_harm:
        scene = plan["tasks"][module.STACK]["decision_scenarios"][0]
        stats["scenario_contrasts"][module.STACK, scene, module.UPPER, module.ORDER]["ci95_high"] = -4.0
    hopper = {"raw_gain": 262.0, "clean_return": 3387.0, "relative_gain_pct": 7.74}
    decision = module.assess_decision(plan, stats, hopper)
    assert decision["writeup_case"] == "C_complete"
    assert not decision["H1"]["passed"]
    assert decision["transfer_classification"]["walker2d"] == "safe_parity"
    assert decision["transfer_classification"][module.STACK] == ("transfer_failed" if stack_harm else "safe_parity")


def test_case_c_incomplete_has_no_joint_safety_claim_or_stackcube_outcome(module, plan, tmp_path):
    plan = {**plan, "selection": {}, "new_episodes": 1234}
    flat = fake_outcomes(module, plan)
    outcomes = {key: row for key, row in flat.items() if key[0] != module.STACK}
    for (task, _, method, _), row in outcomes.items():
        if task == "walker2d" and method == module.UPPER:
            row["returns"] = [0.0, 2.0]
    clean = {(task, seed): True for task in ("walker2d", module.HALF) for seed in plan["seeds"]}
    manifest = module.aggregate(
        plan, outcomes, clean, {}, tmp_path, project_root=ROOT, stackcube_unavailable=True,
    )
    result = manifest["decision"]
    assert manifest["status"] == "incomplete_no_stackcube"
    assert manifest["new_episodes"] == sum(row["episodes"] for row in outcomes.values())
    assert manifest["planned_episodes"] == 1234
    assert result["writeup_case"] == "C_incomplete_no_stackcube"
    assert result["H1"]["assessment"] == "incomplete_not_confirmed"
    assert not result["H1"]["passed"] and result["H1"]["safety_gate_passed"] is None
    assert result["H1"]["tasks"][module.STACK]["confirmed"] is None
    assert result["transfer_classification"] == {"walker2d": "safe_parity", "stackcube": "not_run"}
    assert module.STACK not in result["failure_conditions"]
    assert "StackCube | Not run" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert module.STACK not in (tmp_path / "absolute.csv").read_text(encoding="utf-8")


def fake_outcomes(module, plan):
    outcomes = {}
    for task, settings in plan["tasks"].items():
        for scene, methods in settings["scenario_methods"].items():
            for method in methods:
                for seed in plan["seeds"]:
                    delta = 0
                    if method == module.UPPER and scene in settings["decision_scenarios"]:
                        position = settings["decision_scenarios"].index(scene)
                        delta = position + 1
                    row = {
                        "episode_seeds": [1234, 101237], "episodes": 2, "episode_lengths": [200, 200],
                        "returns": [0.0 + delta, 2.0 + delta],
                    }
                    if task == module.STACK:
                        row.update(
                            success_occupancies=[0.1 + delta / 10, 0.3 + delta / 10],
                            successes=[1, 1], successes_at_end=[0, 1],
                        )
                        if scene == module.CHANGE:
                            row["post_change_success_occupancies"] = [0.2] if method == module.UPPER else [0.2, 0.3]
                    outcomes[task, seed, method, scene] = row
    return outcomes


def test_tables_pool_equal_scene_weights_and_report_missing_post_change_without_imputation(module, plan):
    outcomes = fake_outcomes(module, plan)
    clean = {(task, seed): True for task in plan["tasks"] for seed in plan["seeds"]}
    tables, stats = module.build_tables(plan, outcomes, clean)
    walker_f2 = stats["task_summaries"]["walker2d"]["pooled"][module.LEGACY]
    assert walker_f2["mean"] == walker_f2["ci95_low"] == walker_f2["ci95_high"] == 2.5
    stack_f2 = stats["task_summaries"][module.STACK]["pooled"][module.LEGACY]
    assert stack_f2["mean"] == pytest.approx(20.0)
    post_change = next(
        row for row in tables["paired"] if row["endpoint"] == module.POST_CHANGE
        and row["method"] == module.UPPER and row["baseline"] == module.ORDER
    )
    assert post_change["coverage"] == "paired_unavailable_incomplete_post_change"
    assert post_change["method_episodes_observed"] == 5
    assert post_change["baseline_episodes_observed"] == 10
    assert "mean" not in post_change
    assert any(
        row["task"] == module.STACK and row["endpoint"] == "success_at_end_rate"
        and row["method"] == module.DIRECT and row["mean"] == 50 for row in tables["absolute"]
    )


def test_clean_gate_requires_a_valid_proof_and_equal_float_bytes(module, plan):
    outcomes = fake_outcomes(module, plan)
    clean = {(task, seed): True for task in plan["tasks"] for seed in plan["seeds"]}
    clean[module.STACK, 101] = False
    with pytest.raises(ValueError, match="E4 F3"):
        module.verified_endpoints(plan, outcomes, clean)
    clean[module.STACK, 101] = True
    outcomes[module.STACK, 101, module.UPPER, module.CLEAN]["returns"][0] = -0.0
    with pytest.raises(ValueError, match="E4 F3 failed"):
        module.verified_endpoints(plan, outcomes, clean)


def test_percentile_intervals_and_paired_bootstrap_keep_episode_blocks(module):
    matrix = np.arange(100, dtype=np.float64).reshape((5, 20))
    left, right = matrix + 2, matrix
    result = module.summarize(left - right)
    assert set(result.values()) == {2.0}
    nonconstant = module.summarize(matrix)
    assert nonconstant["ci97_5_low"] <= nonconstant["ci95_low"]
    assert nonconstant["ci97_5_high"] >= nonconstant["ci95_high"]
