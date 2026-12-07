"""Validate frozen E6 manifests and the holdout's reviewed calibration lock."""

from hashlib import sha256
from pathlib import Path

import pytest

import prepare_e6
from dt_corl_delay.oracle_age_eval import configured_oracle_age_offset


ROOT = Path(__file__).resolve().parents[1]


def test_calibration_plan_is_pinned_and_materializes_exactly(tmp_path):
    plan = prepare_e6.prepare(ROOT, tmp_path, "calibration")
    loaded, digest = prepare_e6.load_plan(tmp_path / "manifest.json", ROOT)
    assert loaded == plan
    assert digest == prepare_e6.CALIBRATION_PLAN_SHA256
    assert plan["phase"] == "calibration" and plan["seeds"] == [101, 102]
    assert len(plan["runs"]) == 18 and plan["new_episodes"] == 720
    assert plan["alpha_by_task"] == {}
    assert {(item["task"], item["seed"], item["offset"]) for item in plan["runs"]} == {
        (task, seed, offset) for task in prepare_e6.TASKS for seed in (101, 102) for offset in (-1, 0, 1)
    }
    hardware = plan["hardware_gates"]["iql"]
    assert (hardware["task"], hardware["seed"], hardware["eval_episodes"], hardware["scenarios"]) == (
        "hopper", 103, 20, ["fixed_delay_8"],
    )
    assert hardware["reference"]["summary_sha256"]
    assert all(
        row["seed"] == 101 and row["eval_episodes"] == 2 and row["offset"] == -1
        and row["scenarios"] == ["fixed_delay_2"] for row in plan["repeat_gates"].values()
    )
    path = tmp_path / plan["runs"][0]["config"]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_e6.load_plan(tmp_path / "manifest.json", ROOT)


def test_only_dedicated_e6_first_arrival_configs_are_admitted():
    plan, configs = prepare_e6.reviewed_plan(ROOT, "calibration")
    for item in plan["runs"]:
        config = configs[item["run_id"]]
        assert configured_oracle_age_offset(config) == item["offset"]
        assert item["scenarios"] == ["fixed_delay_2", "fixed_delay_4"]
        assert config["oracle_age_offset_start"] == "first_arrival"
        assert config["eval_seed"] == 31_000_001
    config = configs[plan["runs"][0]["run_id"]]
    with pytest.raises(ValueError, match="dedicated"):
        configured_oracle_age_offset(config | {"oracle_age_offset": 2})
    with pytest.raises(ValueError, match="dedicated"):
        configured_oracle_age_offset(config | {"experiment_series": "ablation_v2_e6_calibration_unknown"})


def test_holdout_uses_new_seeds_and_aliases_only_identical_quantiles():
    lock = {"alpha_by_task": {"hopper": 0.90, "walker2d": 0.95, "halfcheetah": 0.35}}
    plan, configs = prepare_e6.build_plan(ROOT, "holdout", lock)
    clean, delayed = plan["runs"][:18], plan["runs"][18:]
    assert all(item["scenarios"] == ["clean_delay_0"] for item in clean)
    assert all(item["scenarios"] != ["clean_delay_0"] for item in delayed)
    assert plan["seeds"] == [103, 104, 105] and len(plan["runs"]) == 60
    assert plan["new_episodes"] == 4380 and plan["upper_quantile_aliases"] == {"hopper": "upper_quantile_090"}
    assert all(item["eval_seed"] == 41_000_001 and item["eval_episodes"] == 20 for item in plan["runs"])
    assert all(item["eval_seed"] == 41_000_001 and item["eval_episodes"] == 2
               and item["seed"] == 103 and item["method_id"] == "direct" for item in plan["repeat_gates"].values())
    assert all(item["method_id"] != "upper_quantile_calibrated" for item in plan["runs"] if item["task"] == "hopper")
    assert {item["tau"] for item in plan["runs"] if item["method_id"] == "full_hazard_48"} == {48}
    assert {item["tau"] for item in plan["runs"] if item["method_id"] == "full_hazard_12"} == {12}
    assert {configs[item["run_id"]]["aggregation"] for item in plan["runs"] if item["alpha"]} == {"action_mean"}
    assert all(item["scenarios"] == ["clean_delay_0"] for item in plan["runs"] if item["method_id"] == "direct")
    cells = {(item["task"], item["seed"], item["method_id"], scene)
             for item in plan["runs"] for scene in item["scenarios"]}
    assert len(cells) * 20 == plan["new_episodes"]


def test_holdout_lock_requires_independent_review_pin(tmp_path, monkeypatch):
    alphas = {"hopper": 0.90, "walker2d": 0.65, "halfcheetah": 0.35}
    source = {
        "manifest_sha256": prepare_e6.CALIBRATION_PLAN_SHA256, "execution_receipt_sha256": "1" * 64,
        "git_commit": "2" * 40, "source_tree_sha256": "3" * 64, "alpha_by_task": alphas,
    }
    common = {"schema_version": 1, "stage": "e6", "phase": "calibration"}
    report_path = tmp_path / "calibration.json"
    report_digest = prepare_e6.write_config(report_path, {
        **common, **source, "status": "complete", "new_episodes": 720,
    })
    lock_path = tmp_path / "review_lock.json"
    lock = {
        **common, **source, "status": "reviewed", "reviewed_by": "Claude",
        "calibration_sha256": report_digest,
    }
    lock_digest = prepare_e6.write_config(lock_path, lock)
    monkeypatch.setattr(prepare_e6, "CALIBRATION_LOCK_SHA256", None)
    with pytest.raises(ValueError, match="locked until Claude"):
        prepare_e6.prepare(ROOT, tmp_path / "unreviewed", "holdout", lock_path)
    assert not (tmp_path / "unreviewed").exists()

    monkeypatch.setattr(prepare_e6, "CALIBRATION_LOCK_SHA256", lock_digest)
    plan = prepare_e6.prepare(ROOT, tmp_path / "reviewed", "holdout", lock_path)
    assert plan["alpha_by_task"] == alphas
    assert plan["calibration_lock"]["sha256"] == lock_digest
    assert prepare_e6.load_plan(tmp_path / "reviewed/manifest.json", ROOT, calibration_lock=lock_path)[0] == plan

    approved_report = report_path.read_bytes()
    report_path.write_bytes(approved_report.replace(b"\n", b"\r\n"))
    assert prepare_e6.read_calibration_lock(ROOT, lock_path)["alpha_by_task"] == alphas
    report_path.write_bytes(approved_report)
    report_path.write_bytes(report_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_e6.read_calibration_lock(ROOT, lock_path)
    report_path.write_bytes(report_path.read_bytes()[:-1])
    assert sha256(report_path.read_bytes()).hexdigest() == report_digest
    lock_path.unlink()
    wrong_lock = lock | {"alpha_by_task": alphas | {"walker2d": 0.60}}
    wrong_digest = prepare_e6.write_config(lock_path, wrong_lock)
    monkeypatch.setattr(prepare_e6, "CALIBRATION_LOCK_SHA256", wrong_digest)
    with pytest.raises(ValueError, match="does not match its reviewed lock"):
        prepare_e6.read_calibration_lock(ROOT, lock_path)
