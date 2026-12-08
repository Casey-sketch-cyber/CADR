"""Exercise the locked StackCube calibration worklist and analysis without rollouts."""

from argparse import Namespace
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path

import pytest

import aggregate_stackcube_v2_e6 as analysis
import prepare_stackcube_v2_e6 as prepare
import run_stackcube_v2_e6 as runner
from retrain_stackcube_dynamics import DATASET_PATH, checkpoint_path


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def frozen_inputs(monkeypatch):
    sha = "a" * 64
    checkpoints = {seed: {"path": checkpoint_path(seed).as_posix(), "sha256": str(seed % 10) * 64, "bytes": 1}
                   for seed in (101, 102, 103, 104, 105)}
    candidate = {
        "hdf5": {"path": DATASET_PATH.as_posix(), "sha256": "b" * 64, "bytes": 2},
        "metadata": {"path": DATASET_PATH.with_suffix(".json").as_posix(), "sha256": "c" * 64, "bytes": 3},
    }
    monkeypatch.setattr(prepare, "RETRAIN_LOCK_SHA256", sha)

    def checked(root, pin):
        assert root == ROOT and pin == sha
        return checkpoints

    monkeypatch.setattr(prepare, "load_reviewed_checkpoints", checked)
    monkeypatch.setattr(prepare, "verify_candidate", lambda _: candidate)
    return checkpoints, candidate, sha


def test_unreviewed_retrain_lock_blocks_planning_and_execution_before_hardware(monkeypatch, tmp_path):
    monkeypatch.setattr(prepare, "RETRAIN_LOCK_SHA256", None)
    monkeypatch.setattr(prepare, "load_reviewed_checkpoints", lambda *args: pytest.fail("must require reviewed pin"))
    with pytest.raises(ValueError, match="pinned retrain review lock"):
        prepare.prepare(ROOT, tmp_path / "plan")
    assert not (tmp_path / "plan").exists()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "gpu_fingerprint", lambda: pytest.fail("must verify the lock before probing GPU"))
    with pytest.raises(ValueError, match="pinned retrain review lock"):
        runner.run_calibration(Namespace(manifest=manifest, project_root=ROOT))


def test_calibration_planner_uses_the_merged_retrain_lock(monkeypatch):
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


def test_exact_calibration_matrix_retains_original_policy_and_new_dynamics(frozen_inputs, tmp_path):
    checkpoints, candidate, lock = frozen_inputs
    plan = prepare.prepare(ROOT, tmp_path)
    manifest = tmp_path / "manifest.json"
    plan_bytes = manifest.read_bytes()
    assert prepare.load_plan(manifest, ROOT) == (plan, sha256(plan_bytes).hexdigest())
    with pytest.raises(FileExistsError, match="empty output directory"):
        prepare.prepare(ROOT, tmp_path)
    assert manifest.read_bytes() == plan_bytes
    assert plan["retrain_lock_sha256"] == lock
    assert plan["candidate"] == candidate
    assert plan["new_episodes"] == 240 and plan["seeds"] == [101, 102]
    assert len(plan["runs"]) == 6 and all(run["scenarios"] == ["fixed_delay_2", "fixed_delay_4"] for run in plan["runs"])
    assert len({item["run_id"] for item in prepare.plan_items(plan)}) == 8
    for run in plan["runs"]:
        config = json.loads((tmp_path / run["config"]).read_bytes())
        assert config["experiment_series"] == "ablation_v2_e6_calibration_stackcube"
        assert config["environment"]["max_episode_steps"] == 200 and config["act_horizon"] == 8
        assert config["eval_seed"] == 51_000_007 and config["eval_episodes"] == 20
        assert config["record_success_steps"] is True and config["oracle_age_offset_start"] == "first_arrival"
        assert config["oracle_age_offset"] == run["offset"] and config["evaluation_methods"] == [prepare.OFFSET_METHOD]
        pins = {pin["role"]: {key: value for key, value in pin.items() if key != "role"} for pin in run["inputs"]}
        assert pins["dynamics"] == checkpoints[run["seed"]]
        assert pins["dataset"] == candidate["hdf5"] and pins["dataset_metadata"] == candidate["metadata"]
        assert pins["policy"]["path"] == f"runs/formal_v1_dp_stackcube_seed{run['seed']}/checkpoints/best_eval_success_once.pt"
    hardware = plan["hardware_gates"][prepare.SESSION]
    assert (hardware["task"], hardware["seed"], hardware["eval_episodes"], hardware["scenarios"]) == (
        "pickcube", 101, 2, ["fixed_delay_8"],
    )
    repeat = plan["repeat_gates"]["stackcube"]
    assert (repeat["seed"], repeat["offset"], repeat["eval_episodes"], repeat["scenarios"]) == (
        101, -1, 2, ["fixed_delay_2"],
    )
    final_config = tmp_path / plan["runs"][-1]["config"]
    final_config.write_bytes(final_config.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare.load_plan(manifest, ROOT)


def outcome(item, scene, successes, clip=0):
    count, offset = item["eval_episodes"], item["offset"]
    length = 20
    gated = int(scene[-1]) + 1
    flags = [True] * successes + [False] * (length - successes)
    eligible = count * (length - gated)
    effective = offset * (eligible - clip)
    return {
        "episodes": count, "method": prepare.OFFSET_METHOD, "privileged_selected_age": True, "scenario": scene,
        "episode_seeds": [item["eval_seed"] + 100_003 * index for index in range(count)],
        "episode_lengths": [length] * count, "returns": [float(successes)] * count,
        "episode_success_steps": [flags.copy() for _ in range(count)],
        "successes": [float(any(flags))] * count, "successes_at_end": [float(flags[-1])] * count,
        "success_occupancies": [successes / length] * count,
        "age_offset_diagnostics": {
            "decision_steps": count * length, "offset_eligible_steps": eligible, "offset_gated_off_steps": count * gated,
            "effective_offset_sum": effective, "fully_clipped_steps": clip, "mean_applied_offset": effective / eligible,
            "fully_clipped_fraction": clip / eligible,
        },
    }


def make_outcomes(plan, scores, clip_under=False):
    result = {}
    for item in plan["runs"]:
        for scene in item["scenarios"]:
            eligible = item["eval_episodes"] * (20 - int(scene[-1]) - 1)
            clip = eligible // 2 if clip_under and item["offset"] == -1 else 0
            result[item["seed"], item["offset"], scene] = outcome(item, scene, scores[item["offset"]], clip)
    return result


@pytest.mark.parametrize(("scores", "clip", "alpha", "h0", "fallback"), [
    ({0: 20, -1: 8, 1: 16}, False, 0.75, True, False),
    ({0: 20, -1: 12, 1: 8}, False, 0.40, False, False),
    ({0: 20, -1: 14, 1: 16}, True, 0.75, True, False),
    ({0: 20, -1: 20, 1: 20}, False, 0.50, True, True),
    ({0: 20, -1: 9, 1: 11}, False, 0.55, True, False),
    ({0: 20, -1: 20, 1: 10}, False, 0.10, False, False),
    ({0: 20, -1: 10, 1: 20}, False, 0.95, False, False),
])
def test_preregistered_alpha_and_directional_boundaries(frozen_inputs, scores, clip, alpha, h0, fallback):
    plan, _ = prepare.reviewed_plan(ROOT)
    tables, decision = analysis.calibration_tables(plan, make_outcomes(plan, scores, clip_under=clip))
    assert decision["alpha"] == alpha and decision["SC-E6-H0"]["passed"] is h0
    assert decision["zero_cost_fallback"] is fallback
    assert len(tables["absolute"]) == 6 and len(tables["paired"]) == 6 and len(tables["offset_diagnostics"]) == 18
    assert len(tables["scene_costs"]) == 4
    if clip:
        assert decision["mean_under_cost_pp"] == 60
        assert all(scene["costs"]["under"]["realized_offset_magnitude"] == 0.5 for scene in decision["scenes"].values())


def test_rejects_incomplete_or_unmeasurable_calibration(frozen_inputs):
    plan, _ = prepare.reviewed_plan(ROOT)
    outcomes = make_outcomes(plan, {0: 20, -1: 10, 1: 12})
    first = next(iter(outcomes))
    row = outcomes.pop(first)
    with pytest.raises(ValueError, match="all 240"):
        analysis.calibration_tables(plan, outcomes)
    outcomes[first] = row
    for seed in prepare.SEEDS:
        row = outcomes[seed, -1, "fixed_delay_2"]
        row["age_offset_diagnostics"].update(
            fully_clipped_steps=row["age_offset_diagnostics"]["offset_eligible_steps"],
            effective_offset_sum=0, mean_applied_offset=0.0, fully_clipped_fraction=1.0,
        )
    with pytest.raises(ValueError, match="never applied"):
        analysis.calibration_tables(plan, outcomes)


def test_exact_half_way_cost_ratio_rounds_up(frozen_inputs):
    plan, _ = prepare.reviewed_plan(ROOT)
    outcomes = make_outcomes(plan, {0: 20, -1: 9, 1: 11})
    for item in plan["runs"]:
        if item["seed"] == 102 and item["offset"] != 0:
            for scene in item["scenarios"]:
                outcomes[102, item["offset"], scene] = outcome(item, scene, 10)
    _, result = analysis.calibration_tables(plan, outcomes)
    assert result["cost_ratio"] == 0.525 and result["alpha"] == 0.55


def test_aggregation_writes_pending_review_lock_without_raw_episodes(frozen_inputs, tmp_path):
    plan, _ = prepare.reviewed_plan(ROOT)
    evidence = {key: "a" * 64 for key in (
        "manifest_sha256", "execution_receipt_sha256", "retrain_lock_sha256", "git_commit", "source_tree_sha256",
    )}
    output = tmp_path / "summary"
    result = analysis.aggregate(plan, make_outcomes(plan, {0: 20, -1: 8, 1: 16}), evidence, output)
    lock = json.loads((output / "review_lock.json").read_bytes())
    assert result["new_episodes"] == 240 and lock["alpha"] == 0.75 and lock["status"] == "pending_review"
    assert lock["reviewed_by"] is None
    assert lock["calibration_sha256"] == sha256((output / "calibration.json").read_bytes()).hexdigest()
    assert "episode_success_steps" not in (output / "calibration.json").read_text(encoding="utf-8")


def test_success_occupancy_must_match_step_records(frozen_inputs):
    plan, _ = prepare.reviewed_plan(ROOT)
    run = plan["runs"][0]
    row = outcome(run, "fixed_delay_2", 6)
    runner.verify_row(row, run, "fixed_delay_2")
    row["success_occupancies"][0] += 0.01
    with pytest.raises(ValueError, match="differ from step records"):
        runner.verify_row(row, run, "fixed_delay_2")


def test_verified_offset_summary_requires_first_physical_arrival(frozen_inputs):
    plan, _ = prepare.reviewed_plan(ROOT)
    run = plan["runs"][0]
    rows = {scene: outcome(run, scene, 6) for scene in run["scenarios"]}
    identity = {"source_tree_sha256": "tree", "gpu": {"name": "Tesla T4"},
                "package_versions": {"torch": "test"}}
    summary = {
        "local_source_provenance": {"tree_sha256": "tree"}, "deployment_parameter_updates": False,
        "information_boundary": runner.OFFSET_BOUNDARY, "evaluation_methods": [prepare.OFFSET_METHOD],
        "included_privileged_cadr_oracle_age_offset": True, "oracle_age_offset": run["offset"],
        "oracle_age_offset_start": "first_arrival", "runtime": {"device": "Tesla T4", "torch": "test", "cuda": "12.8"},
        "dynamics_training_summary": {"step": 20_000},
        "evaluations": {scene: {prepare.OFFSET_METHOD: row} for scene, row in rows.items()},
    }
    assert runner.verified_rows(summary, run, identity) == rows
    with pytest.raises(ValueError, match="offset run provenance"):
        runner.verified_rows(summary | {"oracle_age_offset_start": "immediate"}, run, identity)
    counts = rows["fixed_delay_2"]["age_offset_diagnostics"]
    counts["offset_gated_off_steps"] -= 20
    counts["offset_eligible_steps"] += 20
    counts["effective_offset_sum"] -= 20
    with pytest.raises(ValueError, match="first-arrival gating differs"):
        runner.verified_rows(summary, run, identity)


@pytest.mark.parametrize("failure", [None, "hardware", "repeat"])
def test_hardware_and_task_gates_precede_any_formal_rollouts(frozen_inputs, tmp_path, monkeypatch, failure):
    args = Namespace(project_root=ROOT, manifest=tmp_path / "plan/manifest.json",
                     outputs=tmp_path / "runs", python=Path("python"), reference=tmp_path, maniskill_root=tmp_path)
    plan = prepare.prepare(ROOT, args.manifest.parent)
    reference = plan["hardware_gates"][prepare.SESSION]["reference"]
    monkeypatch.setattr(runner, "gpu_fingerprint", lambda: reference["gpu"])
    monkeypatch.setattr(runner, "runtime_versions", lambda _: reference["package_versions"])
    monkeypatch.setattr(runner, "official_source", lambda _: {})
    monkeypatch.setattr(runner, "bind_inputs", lambda root, items: {item["run_id"]: {} for item in items})
    monkeypatch.setattr(runner, "lock_batch", lambda _: nullcontext(1))
    monkeypatch.setattr(runner, "evaluator_environment", lambda *args: {})
    monkeypatch.setattr(runner, "frozen_runtime", lambda *args: None)
    calls = []

    def gate(name):
        calls.append(name)
        if name == failure:
            raise ValueError(f"{name} mismatch")
        return {"status": "passed"}

    monkeypatch.setattr(runner, "verify_hardware", lambda *args: gate("hardware"))
    monkeypatch.setattr(runner, "verify_repeats", lambda *args: gate("repeat"))

    def evaluate(_, item, *args):
        calls.append(item["run_id"])
        return {}, sha256(item["run_id"].encode()).hexdigest()

    monkeypatch.setattr(runner, "evaluate", evaluate)
    if failure:
        with pytest.raises(ValueError, match=f"{failure} mismatch"):
            runner.run_calibration(args)
    else:
        runner.run_calibration(args)
    receipt = json.loads((args.outputs / "execution_receipt.json").read_bytes())
    if failure:
        assert calls == (["hardware"] if failure == "hardware" else ["hardware", "repeat"])
        assert receipt["phase"] == "failed" and not receipt["runs"]
    else:
        assert calls == ["hardware", "repeat", *(item["run_id"] for item in plan["runs"])]
        assert receipt["phase"] == "complete" and sum(row["episodes"] for row in receipt["runs"].values()) == 240
