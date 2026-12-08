"""Check the StackCube E6 holdout protocol using only synthetic outcomes."""

from argparse import Namespace
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import pytest

import stackcube_v2_e6_holdout as holdout
from retrain_stackcube_dynamics import DATASET_PATH, checkpoint_path


ROOT = Path(__file__).resolve().parents[1]


def make_plan(alpha):
    lock = {"alpha": alpha, "sha256": "a" * 64, "retrain_lock_sha256": "b" * 64, "source_tree_sha256": "c" * 64}
    weights = {seed: {"path": checkpoint_path(seed).as_posix(), "sha256": str(seed % 10) * 64, "bytes": 1}
               for seed in (101, 102, 103, 104, 105)}
    candidate = {
        "hdf5": {"path": DATASET_PATH.as_posix(), "sha256": "b" * 64, "bytes": 2},
        "metadata": {"path": DATASET_PATH.with_suffix(".json").as_posix(), "sha256": "c" * 64, "bytes": 3},
    }
    return holdout.build_plan(ROOT, weights, candidate, lock)


@pytest.mark.parametrize(("alpha", "expected", "methods"), [(0.65, 1260, 6), (0.90, 1020, 5)])
def test_holdout_plan_uses_all_clean_methods_and_fresh_seeds(alpha, expected, methods):
    plan, configs = make_plan(alpha)
    assert plan["new_episodes"] == expected and plan["seeds"] == [103, 104, 105]
    assert plan["eval_seed"] == 61_000_007 and len(plan["methods"]) == methods
    assert {item["eval_seed"] for item in plan["runs"]} == {61_000_007}
    assert sum(item["scenarios"] == [holdout.CLEAN] for item in plan["runs"]) == methods * 3
    assert all(item["scenarios"] == [holdout.CLEAN] for item in plan["runs"] if item["method_id"] == holdout.DIRECT)
    assert {item["tau"] for item in plan["runs"] if item["method_id"] == holdout.HAZARD_24} == {24}
    assert {item["tau"] for item in plan["runs"] if item["method_id"] == holdout.HAZARD_12} == {12}
    for item in plan["runs"]:
        assert configs[item["run_id"]]["record_success_steps"] is True
        assert configs[item["run_id"]]["environment"]["max_episode_steps"] == 200
        assert configs[item["run_id"]]["cadr_act_horizon"] == 8
        assert configs[item["run_id"]]["include_cadr_oracle_age"] is False
        assert configs[item["run_id"]]["include_oracle_upper_bound"] is False
    assert len({item["run_id"] for item in plan["runs"]}) == len(plan["runs"])
    assert plan["repeat_gates"]["stackcube"]["method_id"] == plan["runs"][0]["method_id"] == holdout.DIRECT


def test_missing_calibration_pin_blocks_plan_and_run_before_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "CALIBRATION_LOCK_SHA256", None)
    monkeypatch.setattr(holdout, "gpu_fingerprint", lambda: pytest.fail("must verify locks first"))
    with pytest.raises(ValueError, match="separately pinned"):
        holdout.prepare(ROOT, tmp_path / "unreviewed")
    assert not (tmp_path / "unreviewed").exists()
    with pytest.raises(ValueError, match="separately pinned"):
        holdout.run_holdout(Namespace(manifest=tmp_path / "manifest.json", project_root=ROOT, calibration_lock=None))


def test_prepare_refuses_nonempty_output(tmp_path, monkeypatch):
    plan, configs = make_plan(0.65)
    monkeypatch.setattr(holdout, "reviewed_plan", lambda *args: (plan, configs))
    (tmp_path / "existing.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="new or empty"):
        holdout.prepare(ROOT, tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["existing.json"]


def test_approved_lock_binds_exact_calibration_results_and_same_retrain(tmp_path, monkeypatch):
    calibration = holdout.calibration
    calibration_plan = {"test": "approved calibration worklist"}
    retrain_sha = "2" * 64
    monkeypatch.setattr(calibration, "RETRAIN_LOCK_SHA256", retrain_sha)
    monkeypatch.setattr(calibration, "reviewed_plan", lambda root: (calibration_plan, {}))
    shared = {
        "schema_version": 1, "stage": calibration.STAGE, "alpha": 0.65,
        "retrain_lock_sha256": retrain_sha, "manifest_sha256": holdout.canonical_digest(calibration_plan),
        "execution_receipt_sha256": "1" * 64, "git_commit": "3" * 40, "source_tree_sha256": "4" * 64,
    }
    report = tmp_path / "calibration.json"
    report_hash = holdout.write_config(report, {
        **shared, "status": "complete", "new_episodes": 240, "training_seeds": [101, 102], "eval_seed": 51_000_007,
        "scenarios": ["fixed_delay_2", "fixed_delay_4"], "endpoint": "mean_success_occupancy", "unit": "pp",
    })
    lock = tmp_path / "review_lock.json"
    lock_hash = holdout.write_config(lock, {
        **shared, "status": "reviewed", "reviewed_by": "Claude", "calibration_sha256": report_hash,
    })
    monkeypatch.setattr(holdout, "CALIBRATION_LOCK_SHA256", lock_hash)
    assert holdout.read_calibration_lock(ROOT, lock)["alpha"] == 0.65
    monkeypatch.setattr(calibration, "RETRAIN_LOCK_SHA256", "5" * 64)
    with pytest.raises(ValueError, match="provenance disagree"):
        holdout.read_calibration_lock(ROOT, lock)
    monkeypatch.setattr(calibration, "RETRAIN_LOCK_SHA256", retrain_sha)
    report.write_bytes(report.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        holdout.read_calibration_lock(ROOT, lock)


def row(item, scene, occupancy):
    flags = [True] * round(100 * occupancy) + [False] * (100 - round(100 * occupancy))
    return {
        "scenario": scene, "method": item["evaluator_method"], "episodes": 20,
        "episode_seeds": [61_000_007 + 100_003 * index for index in range(20)],
        "episode_lengths": [100] * 20, "returns": [float(sum(flags))] * 20,
        "success_occupancies": [occupancy] * 20, "successes": [float(any(flags))] * 20,
        "successes_at_end": [float(flags[-1])] * 20, "episode_success_steps": [flags.copy() for _ in range(20)],
        "privileged_selected_age": False,
    }


def outcomes(plan, *, clean_order=0.50, calibrated=0.70, fixed=0.64, legacy=0.60):
    result = {}
    for item in plan["runs"]:
        method = item["method_id"]
        for scene in item["scenarios"]:
            if scene == holdout.CLEAN:
                value = clean_order if method == holdout.ORDER else 0.50
            else:
                value = {holdout.CALIBRATED: calibrated, holdout.FIXED: fixed,
                         holdout.ORDER: 0.45, holdout.HAZARD_24: legacy, holdout.HAZARD_12: 0.65}[method]
            result[item["seed"], method, scene] = row(item, scene, value)
    return result


def test_h1_no_harm_covers_clean_and_h2_uses_only_delayed_scenes():
    plan, _ = make_plan(0.65)
    tables, result = holdout.analyze(plan, outcomes(plan, clean_order=0.56))
    assert result["harm_scenarios"] == ["clean_delay_0"]
    assert not result["SC-E6-H1"]["passed"] and result["SC-E6-H2"]["passed"]
    assert set(result["per_scenario_safety"]) == set(holdout.SCENARIOS)
    assert len(tables["pooled"]) == 10 and all("clean_delay_0" not in entry["scenarios"] for entry in tables["pooled"])
    assert any(entry["coverage"] == "descriptive_incomplete_post_change" for entry in tables["absolute"])


def test_fixed_alias_is_explicit_and_h1_can_pass():
    plan, _ = make_plan(0.90)
    _, result = holdout.analyze(plan, outcomes(plan, fixed=0.70))
    assert result["upper_quantile_aliases"] == {holdout.CALIBRATED: holdout.FIXED}
    assert result["SC-E6-H1"]["passed"]
    assert result["calibrated_minus_fixed_090"]["mean"] == 0
    assert result["SC-E6-H2"] == {"status": "equal_to_fixed_090", "passed": None}


def test_noninferiority_includes_exact_margin_and_superiority_excludes_zero():
    plan, _ = make_plan(0.65)
    _, result = holdout.analyze(plan, outcomes(plan, calibrated=0.50, fixed=0.53, legacy=0.50))
    assert result["calibrated_minus_fixed_090"]["ci95_low"] == -3
    assert result["SC-E6-H1"]["conditions"]["noninferior_to_fixed_090"]
    assert not result["SC-E6-H1"]["conditions"]["superior_to_full_hazard_24"]
    assert not result["SC-E6-H2"]["passed"]


def test_missing_pair_and_changed_clean_flags_abort():
    plan, _ = make_plan(0.65)
    actual = outcomes(plan)
    missing = next(iter(actual))
    with pytest.raises(ValueError, match="exactly once"):
        holdout.analyze(plan, {key: row for key, row in actual.items() if key != missing})
    actual[103, holdout.CALIBRATED, holdout.CLEAN]["episode_success_steps"][0][0] = False
    with pytest.raises(ValueError, match="clean gate"):
        holdout.analyze(plan, actual)


def test_holdout_clean_failure_stops_before_delayed_work(tmp_path, monkeypatch):
    plan, configs = make_plan(0.65)
    reference = plan["hardware_gates"][holdout.SESSION]["reference"]
    actual = outcomes(plan)
    monkeypatch.setattr(holdout, "load_plan", lambda *args: (plan, "1" * 64))
    monkeypatch.setattr(holdout, "source_fingerprint", lambda _: plan["calibration_lock"]["source_tree_sha256"])
    monkeypatch.setattr(holdout, "gpu_fingerprint", lambda: reference["gpu"])
    monkeypatch.setattr(holdout, "runtime_versions", lambda _: reference["package_versions"])
    monkeypatch.setattr(holdout, "official_source", lambda _: {})
    monkeypatch.setattr(holdout, "bind_inputs", lambda root, items: {item["run_id"]: {} for item in items})
    monkeypatch.setattr(holdout, "lock_batch", lambda _: nullcontext(1))
    monkeypatch.setattr(holdout, "evaluator_environment", lambda *args: {})
    monkeypatch.setattr(holdout, "verify_hardware", lambda *args: {"status": "passed"})
    monkeypatch.setattr(holdout, "verify_repeats", lambda *args: {"status": "passed"})
    monkeypatch.setattr(holdout, "verified_config", lambda _, item: (None, configs[item["run_id"]]))
    actual[103, holdout.CALIBRATED, holdout.CLEAN]["returns"][0] += 1

    def evaluate(_, item, *args):
        assert item["scenarios"] == [holdout.CLEAN]
        return {holdout.CLEAN: actual[item["seed"], item["method_id"], holdout.CLEAN]}, sha256(b"fake").hexdigest()

    monkeypatch.setattr(holdout, "evaluate", evaluate)
    args = Namespace(manifest=tmp_path / "manifest.json", project_root=ROOT, calibration_lock=None, reference=tmp_path,
                     python=Path("python"), maniskill_root=tmp_path, outputs=tmp_path / "runs")
    with pytest.raises(ValueError, match="clean gate"):
        holdout.run_holdout(args)
    receipt, _ = holdout.load_json(args.outputs / "execution_receipt.json")
    assert receipt["phase"] == "failed" and receipt["failed_phase"] == "clean_gate"
    assert len(receipt["runs"]) == 18


def changepoint_trace():
    name = "ood_changepoint"
    item = {"run_id": "fixture", "record_success_steps": True}
    config = {"scenarios": [{"name": name, "type": "changepoint", "change_step": 2}]}
    row = {
        "episode_lengths": [2, 4, 3],
        "episode_success_steps": [[False, False], [False, True, True, False], [False, False, True]],
        "successes": [0.0, 1.0, 1.0],
        "successes_at_end": [0.0, 0.0, 1.0],
        "success_occupancies": [0.0, 0.5, 1 / 3],
        "post_change_success_occupancies": [0.5, 1.0],
    }
    return item, config, {name: row}


def test_trace_integrity_accepts_episodes_ending_before_the_changepoint():
    item, config, rows = changepoint_trace()
    holdout.verify_success_traces(item, config, rows)
    # The archived PickCube hardware preflight has no step traces.
    holdout.verify_success_traces({"record_success_steps": False}, {}, {"fixture": {}})


@pytest.mark.parametrize(("field", "replacement", "message"), [
    ("episode_success_steps", None, "success flags"),
    ("episode_success_steps", [[False, 0], [False, True, True, False], [False, False, True]], "success flags"),
    ("successes", [1.0, 1.0, 1.0], "successes differs"),
    ("successes_at_end", [0.0, 1.0, 1.0], "successes_at_end differs"),
    ("success_occupancies", [0.0, 0.5, 0.5], "success_occupancies differs"),
    ("post_change_success_occupancies", None, "post-change occupancy differs"),
    ("post_change_success_occupancies", [1.0, 0.5], "post-change occupancy differs"),
])
def test_trace_integrity_rejects_missing_or_contradictory_vectors(field, replacement, message):
    item, config, rows = changepoint_trace()
    row = rows["ood_changepoint"]
    if replacement is None:
        del row[field]
    else:
        row[field] = replacement
    with pytest.raises(ValueError, match=message):
        holdout.verify_success_traces(item, config, rows)
