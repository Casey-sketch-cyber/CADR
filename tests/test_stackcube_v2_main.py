import csv
from contextlib import nullcontext
from hashlib import sha256
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
LOCK = "1" * 64


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return tuple(importlib.import_module(name) for name in (
        "prepare_stackcube_v2_main", "run_stackcube_v2_main", "aggregate_stackcube_v2_main",
    ))


@pytest.fixture
def frozen_plan(modules):
    prepare, _, _ = modules
    checkpoints = {
        seed: {"path": f"runs/revision_v2_dp_dynamics_stackcube_seed{seed}/dynamics_checkpoint.pt",
               "sha256": f"{seed:064x}", "bytes": seed}
        for seed in range(101, 106)
    }
    candidate = {
        role: {"path": f"data/StackCube/A.{suffix}", "sha256": digit * 64, "bytes": 100}
        for role, suffix, digit in (("hdf5", "h5", "a"), ("metadata", "json", "b"))
    }
    return prepare.build_plan(ROOT, checkpoints, candidate, LOCK)


def test_plan_is_locked_until_reviewed_hash_is_pinned(modules, tmp_path, monkeypatch):
    prepare, _, _ = modules
    monkeypatch.setattr(prepare, "RETRAIN_LOCK_SHA256", None)
    output = tmp_path / "plan"
    with pytest.raises(ValueError, match="locked until Claude approves"):
        prepare.prepare(tmp_path, output)
    assert not output.exists()


def test_main_planner_uses_the_merged_retrain_lock(modules, monkeypatch):
    prepare, _, _ = modules
    lock = (ROOT / "results/revision/StackCube_v2/review_lock.json").read_bytes().replace(b"\r\n", b"\n")
    assert prepare.RETRAIN_LOCK_SHA256 == sha256(lock).hexdigest()
    verified = object()
    monkeypatch.setattr(prepare, "verify_candidate", lambda _: {})

    def load(root, digest):
        assert root == ROOT and digest == prepare.RETRAIN_LOCK_SHA256
        return verified

    def build(root, checkpoints, candidate, digest):
        assert (root, checkpoints, candidate, digest) == (ROOT, verified, {}, prepare.RETRAIN_LOCK_SHA256)
        return "verified"

    monkeypatch.setattr(prepare, "load_reviewed_checkpoints", load)
    monkeypatch.setattr(prepare, "build_plan", build)
    assert prepare.reviewed_plan(ROOT) == "verified"


def test_plan_binds_all_1100_episodes_to_new_dynamics_and_frozen_policies(modules, frozen_plan):
    prepare, _, _ = modules
    plan, configs = frozen_plan
    assert (len(plan["runs"]), len(configs), plan["new_episodes"]) == (35, 37, 1100)
    assert plan["retrain_lock_sha256"] == LOCK
    assert plan["seeds"] == [101, 102, 103, 104, 105]
    hardware, repeat, *runs = prepare.plan_items(plan)
    assert (hardware["task"], hardware["seed"], hardware["scenarios"], hardware["eval_episodes"]) == (
        "pickcube", 101, ["fixed_delay_8"], 2,
    )
    assert (repeat["method_id"], repeat["seed"], repeat["scenarios"], repeat["eval_episodes"]) == (
        "in_order_age", 101, ["fixed_delay_4"], 2,
    )
    for item in [repeat, *runs]:
        config = configs[item["run_id"]]
        roles = {pin["role"]: pin for pin in item["inputs"]}
        seed = item["seed"]
        assert roles["policy"]["path"] == f"runs/formal_v1_dp_stackcube_seed{seed}/checkpoints/best_eval_success_once.pt"
        assert roles["dynamics"]["path"] == f"runs/revision_v2_dp_dynamics_stackcube_seed{seed}/dynamics_checkpoint.pt"
        assert roles["dataset"]["sha256"] == "a" * 64 and roles["dataset_metadata"]["sha256"] == "b" * 64
        assert config["experiment_series"] == prepare.SERIES and config["environment"]["max_episode_steps"] == 200
        assert config["cadr_act_horizon"] == 8 and config["eval_seed"] == 51000007
        assert item["measure_controller_timing"] == (seed == 101 and item is not repeat)
        if item["method_id"] == "upper_quantile":
            assert config["age_quantile"] == 0.90 and item["tau"] == 12
        if item["method_id"] == "full_hazard":
            assert item["tau"] == 24
    assert len([item for item in runs if item["scenarios"] == ["clean_delay_0"]]) == 10


def test_plan_and_config_mutations_fail_closed(modules, frozen_plan, tmp_path, monkeypatch):
    prepare, _, _ = modules
    plan, configs = frozen_plan
    monkeypatch.setattr(prepare, "reviewed_plan", lambda root: (plan, configs))
    prepare.prepare(tmp_path, tmp_path)
    manifest = tmp_path / "manifest.json"
    assert prepare.load_plan(manifest, tmp_path)[0] == plan
    config = tmp_path / plan["runs"][-1]["config"]
    config.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="digest differs"):
        prepare.load_plan(manifest, tmp_path)


def result_row(item, scene, occupancy=0.5):
    count = item["eval_episodes"]
    return {
        "scenario": scene, "episodes": count,
        "episode_seeds": [item["eval_seed"] + 100_003 * n for n in range(count)],
        "episode_lengths": [2] * count, "returns": [0.0] * count,
        "success_occupancies": [occupancy] * count, "successes": [1] * count,
        "successes_at_end": [1] * count, "episode_success_steps": [[False, True] for _ in range(count)],
        "post_change_success_occupancies": [occupancy] * (count - 1) if scene == "ood_changepoint" else None,
        "controller_timing": {"scope": "controller.act", "cuda_synchronized": True, "samples": 2 * count},
        "inference_ms_p50": 1.0, "inference_ms_p95": 2.0,
    }


def test_aggregation_reports_all_pairs_and_secondary_endpoints(modules, frozen_plan, tmp_path):
    _, runner, aggregate = modules
    plan, _ = frozen_plan
    outcomes = {}
    for item in plan["runs"]:
        method = item["method_id"]
        runner.add_outcomes(outcomes, item, {
            scene: result_row(item, scene, 0.6 if method == "upper_quantile" and scene != aggregate.CLEAN else 0.5)
            for scene in item["scenarios"]
        })
    flags = {str(seed): runner.clean_flags(plan, outcomes, seed) for seed in plan["seeds"]}
    evidence = {"status": "complete", "clean_checks": flags, "formal_episodes": 1100}
    manifest = aggregate.aggregate(plan, outcomes, evidence, tmp_path)
    decision = json.loads((tmp_path / "decision.json").read_bytes())
    assert decision["classification"] == "SC_positive_transfer"
    assert decision["SC-H1"]["passed"] and decision["SC-H2"]["passed"]
    assert decision["SC-F1"]["unmeasured_in_order_scenarios"] == [aggregate.CLEAN]
    assert len(decision["SC-F1"]["tested_scenarios"]) == 4
    for name, count in (("absolute", 71), ("paired", 133), ("pooled", 10), ("timing", 22)):
        with (tmp_path / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count
        if name == "paired":
            incomplete = [row for row in rows if row["scenario"] == aggregate.CHANGE and row["endpoint"] == aggregate.POST_CHANGE]
            assert len(incomplete) == 10 and all(not row["ci95_low"] for row in incomplete)
            assert any(row["method"] == aggregate.ORACLE and row["baseline"] == aggregate.UPPER for row in rows)
    for filename, digest in manifest["files"].items():
        assert sha256((tmp_path / filename).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("positive, legacy_pooled_high, harmed, verdict", [
    (2, 0, False, "SC_positive_transfer"), (3, -1, False, "SC_mixed_f2_triggered"),
    (1, 0, False, "SC_safe_parity"), (2, 0, True, "SC_transfer_failure"),
    (0, -1, False, "SC_transfer_failure"),
])
def test_prespecified_decision_thresholds(modules, frozen_plan, positive, legacy_pooled_high, harmed, verdict):
    _, _, aggregate = modules
    plan, _ = frozen_plan
    settings = plan["tasks"][aggregate.TASK]
    priority = settings["decision_scenarios"]
    contrasts = {
        (scene, aggregate.UPPER, aggregate.ORDER): {"ci95_low": -5, "ci95_high": -4 if harmed else -3}
        for scene in settings["scenarios"] if scene != aggregate.CLEAN
    }
    for index, scene in enumerate(priority):
        contrasts[scene, aggregate.UPPER, aggregate.ORDER] = {"ci95_low": 1 if index < positive else 0, "ci95_high": 2}
        contrasts[scene, aggregate.UPPER, aggregate.LEGACY] = {"ci95_low": 1 if index < 2 else 0, "ci95_high": 2}
    pooled = {(aggregate.UPPER, aggregate.LEGACY): {"mean": -2, "ci95_low": -4, "ci95_high": legacy_pooled_high}}
    decision = aggregate.assess_decision(settings, contrasts, pooled)
    assert decision["classification"] == verdict
    assert decision["SC-H1"]["passed"] == (positive >= 2 and not harmed)
    assert decision["SC-H2"]["passed"] is True
    assert decision["SC-F1"]["triggered"] == harmed


def test_failed_f3_aborts_before_delayed_runs_and_publishes_only_failure(modules, frozen_plan, tmp_path, monkeypatch):
    prepare, runner, aggregate = modules
    plan, _ = frozen_plan
    calls = []
    monkeypatch.setattr(runner, "load_plan", lambda *args: (plan, "d" * 64))
    monkeypatch.setattr(runner, "verify_profile", lambda *args: None)
    monkeypatch.setattr(runner, "gpu_fingerprint", lambda: {})
    monkeypatch.setattr(runner, "runtime_versions", lambda p: {})
    monkeypatch.setattr(runner, "source_fingerprint", lambda p: "e" * 64)
    monkeypatch.setattr(runner, "git_commit", lambda p: "f" * 40)
    monkeypatch.setattr(runner, "bind_inputs", lambda root, items: {item["run_id"]: {} for item in items})
    monkeypatch.setattr(runner, "lock_batch", lambda root: nullcontext())
    monkeypatch.setattr(runner, "evaluator_environment", lambda *args: {})
    monkeypatch.setattr(runner, "verify_hardware", lambda *args: calls.append("hardware") or {"status": "passed"})
    monkeypatch.setattr(runner, "verify_repeats", lambda *args: calls.append("repeat") or {"status": "passed"})

    def run_one(args, item, *unused):
        calls.append(item["run_id"])
        assert item["scenarios"] == [aggregate.CLEAN]
        row = result_row(item, aggregate.CLEAN)
        if item["method_id"] == "upper_quantile":
            row["episode_success_steps"][0].reverse()
        return {aggregate.CLEAN: row}, "0" * 64

    monkeypatch.setattr(runner, "run_one", run_one)
    args = SimpleNamespace(manifest=tmp_path, project_root=tmp_path, reference=tmp_path, outputs=tmp_path, python=tmp_path)
    receipt = json.loads(runner.run_session(args).read_bytes())
    assert receipt["phase"] == runner.ABORT and receipt["f3_failed_seed"] == 101
    assert receipt["clean_checks"]["101"]["episode_success_steps"] is False
    assert calls == ["hardware", "repeat", "stackcube_seed101_direct_clean", "stackcube_seed101_upper_quantile_clean"]
    evidence = {"status": runner.ABORT, "formal_episodes": 20, "clean_checks": receipt["clean_checks"]}
    destination = tmp_path / "publish"
    manifest = aggregate.aggregate(plan, {}, evidence, destination)
    assert set(manifest["files"]) == {"report.md", "decision.json"}
    decision = json.loads((destination / "decision.json").read_bytes())
    assert decision["classification"] == runner.ABORT and decision["SC-H1"] is None
