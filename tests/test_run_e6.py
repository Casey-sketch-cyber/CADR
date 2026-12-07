"""Exercise E6 phase gates with synthetic rows and no simulator calls."""

from argparse import Namespace
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import pytest

import prepare_e6
import run_e6


ROOT = Path(__file__).resolve().parents[1]


def result_row(item, scene, score=1.0):
    count = item["eval_episodes"]
    return {
        "method": item["evaluator_method"], "scenario": scene, "episodes": count,
        "episode_seeds": [item["eval_seed"] + 100_003 * index for index in range(count)],
        "episode_lengths": [2] * count, "returns": [score] * count, "privileged_selected_age": "offset" in item,
    }


def test_zero_offset_is_valid_and_provenance_remains_privileged():
    plan, _ = prepare_e6.reviewed_plan(ROOT, "calibration")
    item = next(row for row in plan["runs"] if row["offset"] == 0)
    identity = {"gpu": {"name": "Tesla T4"}, "package_versions": {"torch": "test"}, "source_tree_sha256": "tree"}
    rows = {scene: result_row(item, scene) for scene in item["scenarios"]}
    for row in rows.values():
        row["age_offset_diagnostics"] = {
            "decision_steps": 40, "offset_eligible_steps": 20, "offset_gated_off_steps": 20,
            "effective_offset_sum": 0, "fully_clipped_steps": 0, "mean_applied_offset": 0.0,
            "fully_clipped_fraction": 0.0,
        }
    summary = {
        "local_source_provenance": {"tree_sha256": "tree"}, "deployment_parameter_updates": False,
        "information_boundary": "privileged_selected_age_evaluation_only",
        "evaluation_methods": ["cadr_oracle_age_offset"],
        "included_privileged_cadr_oracle_age_offset": True,
        "oracle_age_offset": 0, "oracle_age_offset_start": "first_arrival",
        "runtime": {"device": "Tesla T4", "torch": "test", "cuda": "12.8", "dynamics_rollout_dtype": "float32"},
        "evaluations": {scene: {"cadr_oracle_age_offset": row} for scene, row in rows.items()},
    }
    assert run_e6.verified_results(summary, item, identity) == rows
    with pytest.raises(ValueError, match="offset run provenance"):
        run_e6.verified_results(summary | {"oracle_age_offset": -1}, item, identity)
    rows["fixed_delay_2"]["age_offset_diagnostics"]["fully_clipped_steps"] = 1
    with pytest.raises(ValueError, match="invalid E6 offset counts"):
        run_e6.verified_results(summary, item, identity)


def test_unreviewed_holdout_stops_before_gpu_probe(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    prepare_e6.write_config(manifest, {"phase": "holdout"})
    monkeypatch.setattr(prepare_e6, "CALIBRATION_LOCK_SHA256", None)
    monkeypatch.setattr(run_e6, "gpu_fingerprint", lambda: pytest.fail("must check lock before probing GPU"))
    args = Namespace(manifest=manifest, project_root=ROOT, calibration_lock=None)
    with pytest.raises(ValueError, match="locked until Claude"):
        run_e6.run_session(args)


@pytest.fixture
def fake_holdout(tmp_path, monkeypatch):
    tree, commit = "a" * 64, "b" * 40
    plan, _ = prepare_e6.build_plan(ROOT, "holdout", {
        "alpha_by_task": {"hopper": 0.90, "walker2d": 0.65, "halfcheetah": 0.35},
        "source_tree_sha256": tree,
    })
    manifest = tmp_path / "manifest.json"
    digest = prepare_e6.write_config(manifest, plan)
    reference = plan["hardware_gates"]["iql"]["reference"]
    events = []
    monkeypatch.setattr(run_e6, "load_plan", lambda *args, **kwargs: (plan, digest))
    monkeypatch.setattr(run_e6, "gpu_fingerprint", lambda: reference["gpu"])
    monkeypatch.setattr(run_e6, "runtime_versions", lambda _: reference["package_versions"])
    monkeypatch.setattr(run_e6, "git_commit", lambda _: commit)
    monkeypatch.setattr(run_e6, "source_fingerprint", lambda _: tree)
    monkeypatch.setattr(run_e6, "bind_inputs", lambda root, items: {item["run_id"]: {} for item in items})
    monkeypatch.setattr(run_e6, "lock_batch", lambda _: nullcontext(1))
    monkeypatch.setattr(run_e6, "evaluator_environment", lambda *args: {})
    monkeypatch.setattr(run_e6, "frozen_runtime", lambda *args: None)

    def gate(name):
        events.append(name)
        return {"status": "passed"}

    monkeypatch.setattr(run_e6, "verify_hardware", lambda *args: gate("hardware"))
    monkeypatch.setattr(run_e6, "verify_repeats", lambda *args: gate("tasks"))
    args = Namespace(manifest=manifest, project_root=ROOT, calibration_lock=None,
                     python=Path("python"), reference=tmp_path, outputs=tmp_path / "outputs")
    return args, plan, events


@pytest.mark.parametrize("match", [True, False])
def test_holdout_checks_both_preflights_and_all_clean_pairs_first(fake_holdout, monkeypatch, match):
    args, plan, events = fake_holdout

    def evaluate(_, item, *rest):
        events.append(item["run_id"])
        score = 1.0 if match or item["method_id"] == "direct" else 2.0
        return ({scene: result_row(item, scene, score) for scene in item["scenarios"]},
                sha256(item["run_id"].encode()).hexdigest())

    monkeypatch.setattr(run_e6, "evaluate", evaluate)
    assert events == []
    receipt_path = args.outputs / "holdout/execution_receipt.json"
    if match:
        assert run_e6.run_session(args) == receipt_path
        receipt, _ = run_e6.load_json(receipt_path)
        assert receipt["phase"] == "complete"
        assert len(receipt["clean_checks"]) == 9
        assert sum(row["episodes"] for row in receipt["runs"].values()) == 4380
        assert events == ["hardware", "tasks", *(item["run_id"] for item in plan["runs"])]
    else:
        with pytest.raises(ValueError, match="F3 clean equivalence"):
            run_e6.run_session(args)
        receipt, _ = run_e6.load_json(receipt_path)
        assert receipt["phase"] == "failed" and receipt["failed_phase"] == "clean_f3"
        assert events == ["hardware", "tasks", *(item["run_id"] for item in plan["runs"][:18])]


def test_failed_hardware_gate_launches_no_formal_evaluation(fake_holdout, monkeypatch):
    args, _, events = fake_holdout

    def fail(*args):
        raise ValueError("hardware mismatch")

    monkeypatch.setattr(run_e6, "verify_hardware", fail)
    monkeypatch.setattr(run_e6, "evaluate", lambda *args: pytest.fail("must stop at failed hardware gate"))
    with pytest.raises(ValueError, match="hardware mismatch"):
        run_e6.run_session(args)
    receipt, _ = run_e6.load_json(args.outputs / "holdout/execution_receipt.json")
    assert receipt["phase"] == "failed" and receipt["failed_phase"] == "hardware_preflight"
    assert not receipt["runs"] and not events
