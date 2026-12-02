import argparse
from contextlib import nullcontext
import importlib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = "hopper_seed101_in_order_age_preflight"
GRID = "fixture_grid_run"


@pytest.fixture
def runner(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    module = importlib.import_module("run_e2")
    args = argparse.Namespace(project_root=tmp_path, manifest=tmp_path / "manifest.json",
                              outputs=tmp_path / "outputs", reference=tmp_path / "reference",
                              python=tmp_path / "python")
    plan = {
        "scenarios": ["fixed_delay_8"], "eval_episodes": 20, "new_episodes": 20,
        "preflight_episodes": 20, "p2a_plan_sha256": "a" * 64,
        "preflight": {"run_id": PREFLIGHT, "scenarios": ["fixed_delay_8"]},
        "runs": [{"run_id": GRID}],
    }
    references = {101: {"gpu": {"name": "Tesla T4"}, "package_versions": {"torch": "fixture"}}}
    events = []
    proof = {
        "status": "passed", "training_seed": 101, "scenario": "fixed_delay_8", "episodes": 20,
        "episode_seeds_equal": True, "episode_lengths_equal": True, "returns_bitwise_equal": True,
        "summary_sha256": "c" * 64, "reference_summary_sha256": "d" * 64,
    }
    monkeypatch.setattr(module, "load_plan", lambda *_, **__: (plan, "b" * 64))
    monkeypatch.setattr(module, "load_references", lambda _: references)
    monkeypatch.setattr(module, "gpu_fingerprint", lambda: {"name": "Tesla T4", "uuid": "fixture"})
    monkeypatch.setattr(module, "runtime_versions", lambda _: references[101]["package_versions"])
    monkeypatch.setattr(module, "source_fingerprint", lambda _: "e" * 64)
    monkeypatch.setattr(module.subprocess, "check_output", lambda *_, **__: "f" * 40)
    monkeypatch.setattr(module, "bind_runs", lambda _, scope: [{"item": item, "inputs": {}} for item in scope["runs"]])
    monkeypatch.setattr(module, "lock_batch", lambda _: nullcontext(0))
    monkeypatch.setattr(module, "evaluator_environment", lambda *_: {})
    monkeypatch.setattr(module, "require_hash", lambda *_: None)

    def replay(scope_args, scope, run, identity, receipt, lock_fd, env):
        name = run["item"]["run_id"]
        events.append(name)
        if name == PREFLIGHT:
            assert scope_args.outputs == args.outputs / "preflight"
            assert scope == {"scenarios": ["fixed_delay_8"], "eval_episodes": 20}
        else:
            assert scope_args.outputs == args.outputs
            assert module.read_json(args.outputs / "execution_receipt.json")["preflight"] == proof
        receipt["run_summaries"][name] = {"summary_sha256": proof["summary_sha256"], "episodes": 20}

    def verify(*_, source_tree_sha256):
        assert source_tree_sha256 == "e" * 64
        events.append("verify")
        return dict(proof)

    monkeypatch.setattr(module, "run_method", replay)
    monkeypatch.setattr(module, "verify_preflight", verify)
    monkeypatch.setattr(module, "aggregate", lambda *_: events.append("aggregate"))
    return module, args, events, proof


def test_bitwise_mismatch_stops_before_every_grid_run(runner, monkeypatch):
    module, args, events, _ = runner

    def mismatch(*_, **__):
        events.append("verify")
        raise ValueError("E2 preflight differs from archived in-order age: returns_bitwise_equal")

    monkeypatch.setattr(module, "verify_preflight", mismatch)
    with pytest.raises(ValueError, match="returns_bitwise_equal"):
        module.run_e2(args)
    assert events == [PREFLIGHT, "verify"]
    receipt = module.read_json(args.outputs / "execution_receipt.json")
    assert receipt["phase"] == "failed"
    assert receipt["run_summaries"] == {}
    assert "preflight" not in receipt
    assert module.read_json(args.outputs / "e2_status.json")["phase"] == "failed"


def test_pass_persists_preflight_before_grid_and_keeps_episode_counts_separate(runner):
    module, args, events, proof = runner
    path = module.run_e2(args)
    assert events == [PREFLIGHT, "verify", GRID, "aggregate"]
    receipt = module.read_json(path)
    assert receipt["preflight"] == proof
    assert set(receipt["run_summaries"]) == {GRID}
    status = module.read_json(args.outputs / "e2_status.json")
    assert status["phase"] == "complete"
    assert status["verified_preflight_episodes"] == status["verified_episodes"] == 20


def test_resume_rechecks_preflight_and_rejects_changed_candidate_evidence(runner):
    module, args, events, proof = runner
    module.run_e2(args)
    before = dict(proof)
    proof["summary_sha256"] = "1" * 64
    for _ in range(2):
        events.clear()
        with pytest.raises(ValueError, match="preflight result changed"):
            module.run_e2(args)
        assert events == [PREFLIGHT, "verify"]
        assert module.read_json(args.outputs / "execution_receipt.json")["preflight"] == before
