import argparse
from contextlib import nullcontext
import importlib
from pathlib import Path

import pytest


@pytest.mark.parametrize("preflight_matches", [False, True])
def test_holdout_runs_require_the_preflight_receipt(monkeypatch, tmp_path, preflight_matches):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/revision"))
    module = importlib.import_module("run_e3")
    args = argparse.Namespace(project_root=tmp_path, manifest=tmp_path / "manifest.json",
                              outputs=tmp_path / "outputs", reference=tmp_path / "reference",
                              e2_reference=tmp_path / "tuning", python=tmp_path / "python")
    gpu = {"name": "Tesla T4"}
    packages = {"torch": "fixture"}
    plan = {
        "p2a_plan_sha256": "a" * 64, "selection": {"sha256": "b" * 64},
        "references": [{"gpu": gpu, "package_versions": packages}],
        "preflight": {"run_id": "test_preflight", "scenarios": ["fixed_delay_8"]},
        "runs": [{"run_id": "test_holdout"}], "preflight_episodes": 20, "new_episodes": 20,
    }
    proof = {
        "status": "passed", "episodes": 20, "episode_seeds_equal": True,
        "episode_lengths_equal": True, "returns_bitwise_equal": True, "summary_sha256": "c" * 64,
    }
    events = []
    monkeypatch.setattr(module, "load_plan", lambda *a, **kw: (plan, "d" * 64))
    monkeypatch.setattr(module, "load_references", lambda *a: object())
    monkeypatch.setattr(module, "gpu_fingerprint", lambda: gpu)
    monkeypatch.setattr(module, "runtime_versions", lambda _: packages)
    monkeypatch.setattr(module, "source_fingerprint", lambda _: "e" * 64)
    monkeypatch.setattr(module.subprocess, "check_output", lambda *a, **kw: "f" * 40)
    monkeypatch.setattr(module, "bind_runs", lambda _, p: [{"item": row, "inputs": {}} for row in p["runs"]])
    monkeypatch.setattr(module, "lock_batch", lambda _: nullcontext(0))
    monkeypatch.setattr(module, "evaluator_environment", lambda *a: {})
    monkeypatch.setattr(module, "require_hash", lambda *a: None)
    monkeypatch.setattr(module, "verify_runtime", lambda *a: None)

    def run_method(scope_args, scope_plan, run, identity, receipt, lock_fd, env):
        name = run["item"]["run_id"]
        events.append(name)
        if name == "test_preflight":
            assert scope_args.outputs == args.outputs / "preflight"
            assert scope_plan["scenarios"] == ["fixed_delay_8"]
        else:
            assert scope_args.outputs == args.outputs
            assert module.read_json(args.outputs / "execution_receipt.json")["preflight"] == proof
        receipt["run_summaries"][name] = {"episodes": 20, "summary_sha256": proof["summary_sha256"]}

    def compare(*a, **kw):
        events.append("compare")
        if not preflight_matches:
            raise ValueError("returns_bitwise_equal")
        return proof

    monkeypatch.setattr(module, "run_method", run_method)
    monkeypatch.setattr(module, "verify_preflight", compare)
    monkeypatch.setattr(module, "aggregate", lambda *a, **kw: events.append("aggregate"))
    if preflight_matches:
        module.run_e3(args)
        assert events == ["test_preflight", "compare", "test_holdout", "aggregate"]
        status = module.read_json(args.outputs / "e3_status.json")
        assert status["verified_preflight_episodes"] == status["verified_episodes"] == 20
        assert status["phase"] == "complete"
    else:
        with pytest.raises(ValueError, match="returns_bitwise_equal"):
            module.run_e3(args)
        assert events == ["test_preflight", "compare"]
        receipt = module.read_json(args.outputs / "execution_receipt.json")
        assert receipt["phase"] == "failed" and receipt["run_summaries"] == {}
