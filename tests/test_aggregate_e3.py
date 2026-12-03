import importlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("aggregate_e3")


def hypothesis_rows(module):
    return {
        (hypothesis, scene): {
            "hypothesis": hypothesis, "scenario": scene, "ci95_low": 0.0, "ci95_high": 1.0,
        }
        for hypothesis in ("H1", "H2", "H3")
        for scene in module.SCENARIOS
    }


def test_h1_requires_two_strictly_positive_scenes_and_checks_harm_at_all_scenes(module):
    rows = hypothesis_rows(module)
    first, second = module.DECISION_SCENARIOS[:2]
    nonpriority = next(scene for scene in module.SCENARIOS if scene not in module.DECISION_SCENARIOS)
    rows["H1", first]["ci95_low"] = 0.1
    assert not module.assess_decision(list(rows.values()))["H1"]["passed"]

    rows["H1", second]["ci95_low"] = 0.1
    rows["H1", nonpriority].update(ci95_low=-120, ci95_high=-100)
    decisions = module.assess_decision(list(rows.values()))
    assert decisions["H1"]["passed"]
    assert decisions["interpretation_branch"] == "confirmatory_support_vs_in_order"

    rows["H1", nonpriority]["ci95_high"] = -100.1
    decisions = module.assess_decision(list(rows.values()))
    assert not decisions["H1"]["passed"]
    assert decisions["H1"]["harm_scenes"] == [nonpriority]


def test_secondary_rules_use_distinct_scenarios_and_h3_cannot_replace_h1_or_h2(module):
    rows = hypothesis_rows(module)
    priority = module.DECISION_SCENARIOS
    h3_scenes = module.H3_SCENARIOS
    for scene in priority[:2]:
        rows["H2", scene]["ci95_low"] = 0.1
    rows["H3", h3_scenes[0]]["ci95_low"] = 0.1
    decisions = module.assess_decision(list(rows.values()))
    assert not decisions["H2"]["passed"]
    assert not decisions["H3"]["passed"]

    rows["H3", h3_scenes[1]]["ci95_low"] = 0.1
    decisions = module.assess_decision(list(rows.values()))
    assert decisions["H3"]["passed"]
    assert decisions["interpretation_branch"] == "strong_baselines_and_mechanisms"

    rows["H2", priority[2]]["ci95_low"] = 0.1
    decisions = module.assess_decision(list(rows.values()))
    assert not decisions["H1"]["passed"]
    assert decisions["H2"]["passed"]
    assert decisions["H3"]["passed"]
    assert decisions["interpretation_branch"] == "secondary_support_vs_full48_only"


def test_decision_requires_complete_and_unique_hypothesis_rows(module):
    rows = list(hypothesis_rows(module).values())
    with pytest.raises(ValueError, match="all 12 scenes"):
        module.assess_decision(rows[1:])
    with pytest.raises(ValueError, match="duplicate E3 hypothesis result"):
        module.assess_decision(rows + rows[:1])


def test_paired_intervals_resample_episode_differences(module):
    scene = module.SCENARIOS[0]
    baseline = ("in_order_age", 48, None)
    method = ("upper_quantile", 12, 0.9)
    scores = {}
    for seed in module.HOLDOUT_SEEDS:
        original = np.arange(module.EPISODES, dtype=np.float64) * seed
        scores[seed, baseline, scene] = original
        scores[seed, method, scene] = original + 2
    row = module.paired_row(scores, module.HOLDOUT_SEEDS, method, baseline, scene, "H1")
    assert row["mean"] == row["ci95_low"] == row["ci95_high"] == 2.0
    assert row["seed_count"] == 3
    assert row["selection_seeds"] == ""
    assert row["seed_103_mean"] == row["seed_104_mean"] == row["seed_105_mean"] == 2.0


def test_tables_separate_tuning_seeds_and_preserve_all_decomposition_steps(module):
    plan = {"selection": {"tau": 12, "alpha": 0.9}}
    in_order = ("in_order_age", 48, None)
    uq = ("upper_quantile", 12, 0.9)
    map12 = ("ack_map_hazard", 12, None)
    full12 = ("full_hazard", 12, None)
    values = {
        ("direct", 48, None): 1,
        ("full_legacy", 48, None): 2,
        in_order: 3,
        ("cadr_oracle_age", 48, None): 20,
        module.FULL48: 4,
        module.MAP48: 6,
        full12: 5,
        map12: 7,
        uq: 10,
    }
    tuning_offsets = {uq: 100, module.MAP48: 5}
    scores = {
        (seed, method, scene): np.full(
            module.EPISODES, value + (tuning_offsets.get(method, 0) if seed in module.SELECTION_SEEDS else 0)
        )
        for seed in module.FIVE_SEEDS
        for method, value in values.items()
        for scene in module.SCENARIOS
    }
    tables, decisions = module.build_tables(plan, scores)
    assert all(len(tables[key]) == 9 * 12 for key in ("absolute", "paired", "five_seed_summary"))
    assert len(tables["decomposition"]) == 4 * 12
    assert all(decisions[name]["passed"] for name in ("H1", "H2", "H3"))

    h1 = [row for row in tables["paired"] if row["hypothesis"] == "H1"]
    h2 = [row for row in tables["paired"] if row["hypothesis"] == "H2"]
    h3 = [row for row in tables["paired"] if row["hypothesis"] == "H3"]
    assert len(h1) == len(h2) == len(h3) == 12
    assert all(row["mean"] == 7.0 and row["training_seeds"] == "103|104|105" for row in h1)
    assert all(row["mean"] == 6.0 and row["training_seeds"] == "103|104|105" for row in h2)
    assert all(row["mean"] == 4.0 and row["training_seeds"] == "101|102|103|104|105" for row in h3)
    assert all(row["seed_101_mean"] == 7.0 and row["seed_103_mean"] == 2.0 for row in h3)

    first_scene = module.SCENARIOS[0]
    decomposition = [row for row in tables["decomposition"] if row["scenario"] == first_scene]
    assert [(row["method"], row["tau"], row["alpha"]) for row in decomposition] == [
        module.FULL48, full12, map12, uq,
    ]
    assert [row.get("delta_mean") for row in decomposition] == [None, 1.0, 2.0, 3.0]
    five_seed_uq = next(
        row for row in tables["five_seed_summary"] if row["scenario"] == first_scene and row["method"] == uq[0]
    )
    assert five_seed_uq["scope"] == "descriptive_includes_selection_seeds"
    assert five_seed_uq["selection_seeds"] == "101|102"
    assert five_seed_uq["delta_vs_in_order_mean"] == 47.0
