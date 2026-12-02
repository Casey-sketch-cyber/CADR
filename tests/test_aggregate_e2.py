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
        ("upper_quantile", 8, 0.95): all_scores(module, 4.0),
        ("upper_quantile", 12, 0.9): all_scores(module, 4.0),
        ("upper_quantile", 48, 0.95): all_scores(module, 4.0),
        ("ack_map_hazard", 12, None): all_scores(module, 100.0),
        ("full_hazard", 12, None): all_scores(module, 200.0),
    }
    scores["upper_quantile", 8, 0.95]["clean_delay_0"][:] = 500.0
    ranked = module.select_parameters(scores, baseline)
    assert [(row["alpha"], row["tau"]) for row in ranked] == [(0.95, 48), (0.95, 8), (0.9, 12)]
    assert all((row["score_numerator"], row["score_denominator"]) == (1, 1) for row in ranked)


def test_close_rounded_scores_do_not_trigger_tie_break(module):
    baseline = all_scores(module, 0.0)
    better = all_scores(module, 1.0)
    better[module.DECISION_SCENARIOS[0]][0, 0] = np.nextafter(1.0, 2.0)
    ranked = module.select_parameters({
        ("upper_quantile", 48, 0.95): all_scores(module, 1.0),
        ("upper_quantile", 8, 0.75): better,
    }, baseline)
    assert [(row["tau"], row["alpha"]) for row in ranked] == [(8, 0.75), (48, 0.95)]
    assert [row["mean_paired_return_delta"] for row in ranked] == [1.0, 1.0]
    assert Fraction(ranked[0]["score_numerator"], ranked[0]["score_denominator"]) > 1


def test_tables_include_all_scenes_controls_and_seedwise_paired_deltas(module):
    baseline = all_scores(module, 1.0)
    candidate = all_scores(module, 4.0)
    for samples in candidate.values():
        samples[1] = 6.0
    scores = {
        ("upper_quantile", 12, 0.95): candidate,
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
