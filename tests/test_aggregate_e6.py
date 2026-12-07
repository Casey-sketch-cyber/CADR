import csv
from fractions import Fraction
from hashlib import sha256
import importlib
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = {
    "manifest_sha256": "1" * 64, "execution_receipt_sha256": "2" * 64,
    "git_commit": "3" * 40, "source_tree_sha256": "4" * 64,
}


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("aggregate_e6"), importlib.import_module("prepare_e6")


def diagnostics(count, offset, clipped=0):
    return {
        "decision_steps": 3 * count, "offset_eligible_steps": 2 * count, "offset_gated_off_steps": count,
        "effective_offset_sum": offset * (2 * count - clipped), "fully_clipped_steps": clipped,
        "mean_applied_offset": offset * (2 * count - clipped) / (2 * count),
        "fully_clipped_fraction": clipped / (2 * count),
    }


def synthetic_outcomes(plan, return_for, clipping_for=None):
    rows = {}
    for run in plan["runs"]:
        count = run["eval_episodes"]
        for scene in run["scenarios"]:
            cell = run["task"], run["seed"], run["method_id"], scene
            row = {
                "method": run["evaluator_method"], "scenario": scene, "episodes": count,
                "episode_seeds": [run["eval_seed"] + 100_003 * index for index in range(count)],
                "episode_lengths": [3] * count, "returns": [float(return_for(cell))] * count,
                "privileged_selected_age": plan["phase"] == "calibration",
            }
            if plan["phase"] == "calibration":
                row["age_offset_diagnostics"] = diagnostics(count, run["offset"], clipping_for(cell))
            rows[cell] = row
    return rows


def calibrated_fixture(modules):
    aggregate, prepare = modules
    plan, _ = prepare.build_plan(ROOT, "calibration", None)
    under = {"hopper": 6, "walker2d": 8, "halfcheetah": 9}

    def returns(cell):
        task, _, method, _ = cell
        return {aggregate.OFFSETS[-1]: under[task], aggregate.OFFSETS[0]: 10,
                aggregate.OFFSETS[1]: 8 if task == "halfcheetah" else 9}[method]

    def clipping(cell):
        task, _, method, scene = cell
        return 20 if (task, method, scene) == ("walker2d", aggregate.OFFSETS[-1], "fixed_delay_2") else 0

    return plan, synthetic_outcomes(plan, returns, clipping)


def holdout_fixture(modules, alphas=None):
    aggregate, prepare = modules
    plan, _ = prepare.build_plan(ROOT, "holdout", {
        "alpha_by_task": alphas or {"hopper": 0.90, "walker2d": 0.70, "halfcheetah": 0.30},
    })

    def returns(cell):
        task, _, method, scene = cell
        if scene == aggregate.CLEAN:
            return 3000
        if task == "halfcheetah" and method == aggregate.LEGACY:
            return 1100
        return {
            aggregate.ORDER: 1000, aggregate.LEGACY: 1050, aggregate.MATCHED_HAZARD: 1020,
            aggregate.FIXED: 1020, aggregate.CALIBRATED: 1100,
        }[method]

    return plan, synthetic_outcomes(plan, returns)


def test_rounding_prefers_larger_value_only_at_exact_midpoint(modules):
    aggregate, _ = modules
    mid = Fraction(29, 40)
    just_below = mid - Fraction(1, 10**30)
    assert aggregate.alpha_from_costs(mid, 1 - mid) == Fraction(3, 4)
    assert aggregate.alpha_from_costs(just_below, 1 - just_below) == Fraction(7, 10)
    assert aggregate.alpha_from_costs(Fraction(1), Fraction(0)) == Fraction(19, 20)
    assert aggregate.alpha_from_costs(Fraction(0), Fraction(1)) == Fraction(1, 10)
    assert aggregate.alpha_from_costs(Fraction(0), Fraction(0)) == Fraction(1, 2)


def test_calibration_uses_realized_offsets_and_publishes_only_aggregates(modules, tmp_path):
    aggregate, _ = modules
    plan, rows = calibrated_fixture(modules)
    manifest = aggregate.aggregate(plan, rows, EVIDENCE, tmp_path)
    report = json.loads((tmp_path / "calibration.json").read_bytes())
    assert manifest["new_episodes"] == report["new_episodes"] == 720
    assert report["alpha_by_task"] == {"hopper": 0.80, "walker2d": 0.75, "halfcheetah": 0.35}
    assert report["H0"]["passed"] is True
    walker = report["tasks"]["walker2d"]
    assert walker["mean_under_cost"] == 3
    fixed_two = walker["scenarios"]["fixed_delay_2"]
    assert fixed_two["under_cost_before_normalization"] == 2 and fixed_two["under_cost"] == 4
    assert fixed_two["offset_diagnostics"]["-1"] == {"mean_applied_offset": -0.5, "fully_clipped_fraction": 0.5}
    assert set(manifest["files"]) == {"absolute.csv", "paired.csv", "offset_diagnostics.csv", "calibration.json", "report.md"}
    for name, digest in manifest["files"].items():
        assert sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    with (tmp_path / "offset_diagnostics.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == 54


@pytest.mark.parametrize("problem", ["fully_clipped", "order", "misreported_counts"])
def test_invalid_calibration_cannot_write_selection(modules, tmp_path, problem):
    aggregate, _ = modules
    plan, rows = calibrated_fixture(modules)
    keys = [("walker2d", seed, aggregate.OFFSETS[-1], "fixed_delay_2") for seed in plan["seeds"]]
    if problem == "fully_clipped":
        for key in keys:
            rows[key]["age_offset_diagnostics"] = diagnostics(20, -1, 40)
    elif problem == "order":
        rows[keys[0]]["episode_seeds"].reverse()
    else:
        rows[keys[0]]["age_offset_diagnostics"]["effective_offset_sum"] = 0
    with pytest.raises(ValueError, match="undefined|invalid E6"):
        aggregate.aggregate(plan, rows, EVIDENCE, tmp_path)
    assert not list(tmp_path.iterdir())


def test_holdout_reports_all_pairs_without_double_counting_identical_arms(modules, tmp_path):
    aggregate, _ = modules
    plan, rows = holdout_fixture(modules)
    manifest = aggregate.aggregate(plan, rows, EVIDENCE, tmp_path)
    report = json.loads((tmp_path / "decision.json").read_bytes())
    assert manifest["new_episodes"] == 4380
    assert report["upper_quantile_aliases"] == {"hopper": aggregate.FIXED}
    assert all(report[name]["passed"] is True for name in ("H1", "H2", "H2b"))
    half_legacy = report["tasks"]["halfcheetah"]["pooled_calibrated_contrasts"][aggregate.LEGACY]
    assert half_legacy["ci95_high"] == 0
    hopper_fixed = report["tasks"]["hopper"]["pooled_calibrated_contrasts"][aggregate.FIXED]
    assert hopper_fixed == {"same_execution": True, "mean": 0, "ci95_low": 0, "ci95_high": 0}
    for name, total in (("absolute", 78), ("paired", 165), ("pooled", 30)):
        with (tmp_path / f"{name}.csv").open(newline="", encoding="utf-8") as stream:
            assert len(list(csv.DictReader(stream))) == total


def test_holdout_one_unsafe_scenario_fails_despite_positive_pooled_return(modules):
    aggregate, _ = modules
    plan, rows = holdout_fixture(modules, {"hopper": 0.90, "halfcheetah": 0.90, "walker2d": 0.7})
    scene = plan["tasks"]["walker2d"]["decision_scenarios"][0]
    for cell, row in rows.items():
        if (cell[0], cell[2], cell[3]) == ("walker2d", aggregate.CALIBRATED, scene):
            row["returns"] = [900.0] * 20
    scores = aggregate.validate_outcomes(plan, rows)
    _, result = aggregate.holdout(plan, rows, scores)
    assert result["H2"]["passed"] is False
    assert result["H2"]["no_scenario_harm_triggered"] is True  # Exactly at −M is allowed.
    assert result["H1"]["improves_over_fixed_alpha"] is False  # Aliased values are exactly equal.
    for cell, row in rows.items():
        if (cell[0], cell[2], cell[3]) == ("walker2d", aggregate.CALIBRATED, scene):
            row["returns"] = [899.0] * 20
        if cell[0] == "walker2d" and cell[2] == aggregate.LEGACY and cell[3] != aggregate.CLEAN:
            row["returns"] = [850.0] * 20
    scores = aggregate.validate_outcomes(plan, rows)
    _, result = aggregate.holdout(plan, rows, scores)
    assert result["H2"] == {"passed": False, "improves_over_legacy": True, "no_scenario_harm_triggered": False}
    assert result["tasks"]["walker2d"]["harm_scenarios"] == [scene]


def test_hopper_noninferiority_treats_margin_equality_as_passing(modules):
    aggregate, _ = modules
    plan, rows = holdout_fixture(modules, {"hopper": 0.8, "halfcheetah": 0.3, "walker2d": 0.7})
    arm = {aggregate.CALIBRATED: 1100, aggregate.FIXED: 1200}
    for cell, row in rows.items():
        if cell[0] == "hopper" and cell[2] in arm and cell[3] != aggregate.CLEAN:
            row["returns"] = [float(arm[cell[2]])] * 20
    scores = aggregate.validate_outcomes(plan, rows)
    _, result = aggregate.holdout(plan, rows, scores)
    assert result["tasks"]["hopper"]["pooled_calibrated_contrasts"][aggregate.FIXED]["ci95_low"] == -100
    assert result["H2b"]["passed"] is True


def test_clean_gate_uses_bitwise_returns_including_signed_zero(modules, tmp_path):
    aggregate, _ = modules
    plan, rows = holdout_fixture(modules)
    direct = rows["hopper", 103, aggregate.DIRECT, aggregate.CLEAN]
    fixed = rows["hopper", 103, aggregate.FIXED, aggregate.CLEAN]
    direct["returns"][0], fixed["returns"][0] = 0.0, -0.0
    assert np.array_equal(direct["returns"], fixed["returns"])
    with pytest.raises(ValueError, match="bitwise gate failed"):
        aggregate.aggregate(plan, rows, EVIDENCE, tmp_path)
    assert not list(tmp_path.iterdir())
