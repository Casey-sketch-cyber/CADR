import importlib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_dm4prime_requires_same_t4_and_passed_e2_preflight(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    module = importlib.import_module("run_dm4prime")
    e2_digest = "1" * 64
    preflight_digest = "2" * 64
    reference_digest = "3" * 64
    plan = {
        "preflight": {"seed": 101, "scenarios": ["fixed_delay_8"]},
        "preflight_episodes": 20,
        "references": [{"seed": 101, "summary_sha256": reference_digest}],
    }
    identity = {
        "gpu": {"name": "Tesla T4", "uuid": "example_device"},
        "package_versions": {"torch": "2.8.0+cu128"},
        "git_commit": "4" * 40, "source_tree_sha256": "5" * 64, "p2a_plan_sha256": "6" * 64,
    }
    proof = {
        "status": "passed", "training_seed": 101, "scenario": "fixed_delay_8", "episodes": 20,
        "episode_seeds_equal": True, "episode_lengths_equal": True, "returns_bitwise_equal": True,
        "summary_sha256": preflight_digest, "reference_summary_sha256": reference_digest,
    }
    receipt = {"schema_version": 1, "phase": "running", "preflight": proof,
               "identity": {**identity, "manifest_sha256": e2_digest}}
    monkeypatch.setattr(module, "load_e2_plan", lambda *_, **__: (plan, e2_digest))
    monkeypatch.setattr(module, "read_json", lambda _: receipt)

    accepted = module.e2_gate(ROOT, tmp_path / "execution_receipt.json", identity)
    assert accepted["preflight_summary_sha256"] == preflight_digest

    other_gpu = {**identity, "gpu": {**identity["gpu"], "uuid": "another_device"}}
    with pytest.raises(ValueError, match="verified E2 preflight"):
        module.e2_gate(ROOT, tmp_path / "execution_receipt.json", other_gpu)

    proof["returns_bitwise_equal"] = False
    with pytest.raises(ValueError, match="verified E2 preflight"):
        module.e2_gate(ROOT, tmp_path / "execution_receipt.json", identity)
