import importlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("aggregate_e2")


def all_scores(module, value):
    return {scene: np.full((2, module.EVAL_EPISODES), value, dtype=np.float64) for scene in module.SCENARIOS}


def test_selection_uses_only_priority_scenes_and_breaks_exact_ties(module):
    baseline = all_scores(module, 3.0)
    scores = {
        ("upper_quantile", 8, 0.9): all_scores(module, 4.0),
        ("upper_quantile", 12, 0.75): all_scores(module, 4.0),
        ("upper_quantile", 48, 0.9): all_scores(module, 4.0),
        ("ack_map_hazard", 12, None): all_scores(module, 100.0),
        ("full_hazard", 12, None): all_scores(module, 200.0),
    }
    scores["upper_quantile", 8, 0.9]["clean_delay_0"][:] = 500.0
    selection = module.select_parameters(scores, baseline)
    ranked = selection["ranked_after_filter"]
    assert selection["feasible_count"] == 3 and not selection["fallback_used"]
    assert [(row["alpha"], row["tau"]) for row in ranked] == [(0.9, 48), (0.9, 8), (0.75, 12)]
    assert all((row["score_numerator"], row["score_denominator"]) == (1, 1) for row in ranked)


def test_close_rounded_scores_do_not_trigger_tie_break(module):
    baseline = all_scores(module, 0.0)
    better = all_scores(module, 1.0)
    better[module.DECISION_SCENARIOS[0]][0, 0] = np.nextafter(1.0, 2.0)
    ranked = module.select_parameters({
        ("upper_quantile", 48, 0.9): all_scores(module, 1.0),
        ("upper_quantile", 8, 0.6): better,
    }, baseline)["ranked_after_filter"]
    assert [(row["tau"], row["alpha"]) for row in ranked] == [(8, 0.6), (48, 0.9)]
    assert [row["mean_paired_return_delta"] for row in ranked] == [1.0, 1.0]
    assert Fraction(ranked[0]["score_numerator"], ranked[0]["score_denominator"]) > 1


def test_feasibility_uses_all_scenes_and_strict_exact_margin(module):
    baseline = all_scores(module, 0.0)
    violating = all_scores(module, 10.0)
    touching = all_scores(module, 1.0)
    scene = "fixed_delay_2"
    touching[scene][:] = -300.0
    violating[scene][:] = -300.0
    violating[scene][0, 0] = np.nextafter(-300.0, -np.inf)
    selection = module.select_parameters({
        ("upper_quantile", 8, 0.9): violating,
        ("upper_quantile", 48, 0.6): touching,
    }, baseline)
    assert selection["feasible_count"] == 1 and not selection["fallback_used"]
    assert selection["selected"]["tau"] == 48
    rejected, feasible = selection["ranked_grid"]
    assert rejected["rank_after_filter"] is None and not rejected["feasible"]
    assert feasible["rank_after_filter"] == 1 and not feasible["violations"]
    violation, = rejected["violations"]
    assert violation["scenario"] == scene
    assert violation["mean_paired_return_delta"] == -300.0
    assert Fraction(violation["score_numerator"], violation["score_denominator"]) < -300


def test_all_excluded_use_maximin_then_priority_alpha_and_tau(module):
    baseline = all_scores(module, 0.0)
    scores = {
        ("upper_quantile", 8, 0.6): all_scores(module, 10.0),
        ("upper_quantile", 8, 0.75): all_scores(module, 4.0),
        ("upper_quantile", 12, 0.9): all_scores(module, 5.0),
        ("upper_quantile", 48, 0.75): all_scores(module, 5.0),
        ("upper_quantile", 8, 0.9): all_scores(module, 5.0),
    }
    for values in scores.values():
        values["fixed_delay_2"][:] = -400.0
    scores["upper_quantile", 8, 0.6]["fixed_delay_2"][:] = -401.0
    selection = module.select_parameters(scores, baseline)
    assert selection["feasible_count"] == 0 and selection["fallback_used"]
    assert all(not row["feasible"] for row in selection["ranked_grid"])
    assert selection["ranked_grid"][0]["tau"] == 8
    after = selection["ranked_after_filter"]
    assert [(row["tau"], row["alpha"]) for row in after] == [
        (12, 0.9), (8, 0.9), (48, 0.75), (8, 0.75), (8, 0.6),
    ]
    assert [row["rank_after_filter"] for row in after] == [1, 2, 3, 4, 5]


def test_tables_include_all_scenes_controls_and_seedwise_paired_deltas(module):
    baseline = all_scores(module, 1.0)
    candidate = all_scores(module, 4.0)
    for samples in candidate.values():
        samples[1] = 6.0
    scores = {
        ("upper_quantile", 12, 0.9): candidate,
        ("ack_map_hazard", 12, None): all_scores(module, 7.0),
        ("full_hazard", 12, None): all_scores(module, 8.0),
    }
    absolute, paired = module.tables_for({"selection_rule": {"method_id": "upper_quantile"}}, scores, baseline)
    assert len(absolute) == 12 * 4 and len(paired) == 12 * 3
    assert {row["scenario"] for row in paired} == set(module.SCENARIOS)
    assert {row["method_id"] for row in paired if row["scope"] == "mechanism_control"} == {
        "ack_map_hazard", "full_hazard",
    }
    for row in paired:
        if row["method_id"] == "upper_quantile":
            assert [row["mean"], row["seed101_mean"], row["seed102_mean"]] == [4.0, 3.0, 5.0]


def paired_summary(module):
    config = {
        "eval_seed": module.EVAL_SEED, "scenarios": [{"name": name} for name in module.SCENARIOS],
    }
    summary = {
        "deployment_parameter_updates": False,
        "information_boundary": "delayed_observation_and_revealed_acks_only",
        "evaluation_methods": ["cadr"],
        "evaluations": {
            name: {"cadr": {
                "method": "upper_quantile_a75", "privileged_selected_age": False,
                "scenario": name, "episodes": module.EVAL_EPISODES,
                "episode_seeds": module.expected_episode_seeds(config),
                "episode_lengths": [7] * module.EVAL_EPISODES,
                "returns": [2.5] * module.EVAL_EPISODES,
            }}
            for name in module.SCENARIOS
        },
    }
    return summary, config


@pytest.mark.parametrize(("field", "bad"), [
    ("episode_seeds", list(range(20))),
    ("episode_lengths", [0] + [7] * 19),
    ("privileged_selected_age", True),
    ("method", "cadr_iql"),
])
def test_read_results_refuses_unpaired_or_mislabeled_rows(module, field, bad):
    summary, config = paired_summary(module)
    row = summary["evaluations"]["fixed_delay_2"]["cadr"]
    module.read_results(summary, config, "cadr", "upper_quantile_a75")
    row[field] = bad
    with pytest.raises(ValueError, match="invalid"):
        module.read_results(summary, config, "cadr", "upper_quantile_a75")


@pytest.fixture
def preflight_case(module, tmp_path):
    summary, config = paired_summary(module)
    scenario = module.PREFLIGHT_SCENARIO
    (baseline_scenario,) = (scene for scene in config["scenarios"] if scene["name"] == scenario)
    config_path = tmp_path / "preflight_config.json"
    module.write_json(config_path, dict(config, scenarios=[baseline_scenario]))
    run_id = "hopper_seed101_in_order_age_preflight"
    method = "cadr_iql_ablation_in_order_age"
    result = summary["evaluations"][scenario]["cadr"]
    result.update(method=method, returns=[0.0] * module.EVAL_EPISODES)
    runtime = {"device": "Tesla T4", "cuda": "12.8", "torch": "2.8.0+cu128", "dynamics_rollout_dtype": "float32"}
    summary.update(
        runtime=runtime, evaluations={scenario: {"cadr": result}},
        local_source_provenance={"tree_sha256": "a" * 64},
    )
    summary_path = tmp_path / "runs" / "preflight" / run_id / "summary.json"
    summary_path.parent.mkdir(parents=True)
    module.write_json(summary_path, summary)
    plan = {"preflight": {
        "run_id": run_id, "seed": 101, "scenarios": [scenario], "method_id": "in_order_age",
        "evaluation_key": "cadr", "evaluator_method": method, "config": config_path.name,
        "config_sha256": module.load_json(config_path)[1], "inputs": [],
    }, "runs": []}
    references = {101: {
        "config": config, "evaluation_key": "cadr", "evaluator_method": method, "inputs": [],
        "results": {scenario: dict(result, returns=result["returns"].copy())},
        "runtime": runtime, "summary_sha256": "b" * 64,
        "gpu": {"name": "Tesla T4", "memory.total": "15360", "driver_version": "580.82.07"},
        "package_versions": {"torch": "2.8.0+cu128"},
    }}
    return plan, tmp_path / "manifest.json", tmp_path / "runs", references, summary_path


def test_preflight_checks_float_bits_and_source_tree(module, preflight_case):
    plan, manifest, outputs, references, summary_path = preflight_case
    verified = module.verify_preflight(plan, manifest, outputs, references, source_tree_sha256="a" * 64)
    assert verified["episodes"] == 20 and verified["returns_bitwise_equal"]
    with pytest.raises(ValueError, match="runtime or source"):
        module.verify_preflight(plan, manifest, outputs, references, source_tree_sha256="c" * 64)
    changed, _ = module.load_json(summary_path)
    changed["evaluations"][module.PREFLIGHT_SCENARIO]["cadr"]["returns"][0] = -0.0
    module.write_json(summary_path, changed)
    with pytest.raises(ValueError, match="returns_bitwise_equal"):
        module.verify_preflight(plan, manifest, outputs, references)


def test_aggregation_cannot_reuse_a_failed_or_forged_gate_receipt(module, preflight_case):
    plan, manifest, outputs, references, _ = preflight_case
    ref = references[101]
    receipt = {
        "schema_version": 1, "phase": "complete", "run_summaries": {},
        "identity": {
            "manifest_sha256": "digest", "p2a_plan_sha256": module.P2A_PLAN_SHA256,
            "gpu": ref["gpu"], "package_versions": ref["package_versions"],
            "source_tree_sha256": "a" * 64, "git_commit": "c" * 40,
        },
    }
    path = outputs / "execution_receipt.json"
    module.write_json(path, receipt)
    with pytest.raises(ValueError, match="no passed preflight"):
        module.load_runs(plan, manifest, "digest", outputs, references)
    receipt["preflight"] = {"status": "passed"}
    module.write_json(path, receipt)
    with pytest.raises(ValueError, match="disagrees"):
        module.load_runs(plan, manifest, "digest", outputs, references)
