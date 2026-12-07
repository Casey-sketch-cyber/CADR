"""Check the E4 preflight and clean gate without running a simulator."""

from argparse import Namespace
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

import run_e4


@pytest.fixture
def frozen_input(tmp_path):
    payload = b"frozen input"
    path = tmp_path / "asset"
    path.write_bytes(payload)
    return path, {"path": path.name, "sha256": sha256(payload).hexdigest(), "role": "dataset_metadata"}


def test_metadata_is_verified_with_or_without_a_recorded_size(tmp_path, frozen_input):
    path, pin = frozen_input
    rows = [{"run_id": "digest_only", "inputs": [pin]},
            {"run_id": "digest_and_size", "inputs": [dict(pin, bytes=path.stat().st_size)]}]
    expected = {"dataset_metadata": [(path, pin["sha256"])]}
    assert run_e4.bind_inputs(tmp_path, rows) == {"digest_only": expected, "digest_and_size": expected}
    rows[1]["inputs"][0]["bytes"] += 1
    with pytest.raises(ValueError, match="size mismatch"):
        run_e4.bind_inputs(tmp_path, rows)


@pytest.mark.parametrize(("override", "error"), [
    ({"sha256": "0" * 64}, "SHA-256 mismatch"),
    ({"bytes": 0}, "size mismatch"),
    ({"bytes": None}, "invalid frozen input size"),
])
def test_metadata_rejects_wrong_hash_or_declared_size(tmp_path, frozen_input, override, error):
    _, pin = frozen_input
    with pytest.raises(ValueError, match=error):
        run_e4.bind_inputs(tmp_path, [{"run_id": "run", "inputs": [pin | override]}])


@pytest.mark.parametrize("role", ["policy", "dynamics", "dataset"])
def test_frozen_model_and_data_require_a_recorded_size(tmp_path, frozen_input, role):
    _, pin = frozen_input
    with pytest.raises(ValueError, match=f"missing frozen input size for {role}"):
        run_e4.bind_inputs(tmp_path, [{"run_id": "run", "inputs": [dict(pin, role=role)]}])


def test_public_review_artifact_is_bound_to_checked_out_git_bytes(tmp_path, monkeypatch):
    name = run_e4.STACKCUBE_VERDICT
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    report = b'{"status":"not_equivalent"}\n'
    path.write_bytes(report)
    monkeypatch.setattr(run_e4.subprocess, "run", lambda *a, **k: CompletedProcess(a, 1, b""))
    with pytest.raises(ValueError, match="unreviewed"):
        run_e4.reviewed_json(tmp_path, name)
    monkeypatch.setattr(run_e4.subprocess, "run", lambda *a, **k: CompletedProcess(a, 0, report))
    assert run_e4.reviewed_json(tmp_path, name) == (json.loads(report), sha256(report).hexdigest())
    path.write_bytes(report.replace(b"\n", b"\r\n"))
    assert run_e4.reviewed_json(tmp_path, name) == (json.loads(report), sha256(report).hexdigest())
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="differs from"):
        run_e4.reviewed_json(tmp_path, name)


def test_candidate_changes_only_the_stackcube_dataset_pin():
    dataset = {"role": "dataset", "path": "replay.h5", "bytes": 123, "sha256": "1" * 64}
    metadata = {"role": "dataset_metadata", "path": "replay.json", "sha256": "2" * 64}
    checkpoint = {"role": "policy", "path": "policy.pt", "bytes": 456, "sha256": "3" * 64}
    item = {"task": "stackcube", "config_sha256": "4" * 64, "inputs": [dataset, metadata, checkpoint]}
    verdict = {"candidate_a": {"bytes": 789, "sha256": "5" * 64, "metadata_sha256": metadata["sha256"]}}
    adjusted = run_e4.bind_stackcube_candidate(item, verdict)
    assert adjusted["inputs"] == [dataset | {"bytes": 789, "sha256": "5" * 64}, metadata, checkpoint]
    assert adjusted["config_sha256"] == item["config_sha256"] and item["inputs"][0] == dataset
    pickcube = {**item, "task": "pickcube"}
    assert run_e4.bind_stackcube_candidate(pickcube, verdict) == pickcube
    verdict["candidate_a"]["metadata_sha256"] = "6" * 64
    with pytest.raises(ValueError, match="metadata differs"):
        run_e4.bind_stackcube_candidate(item, verdict)


def test_later_checkout_admits_only_the_pinned_mujoco_receipt(tmp_path, monkeypatch):
    path = tmp_path / "execution_receipt.json"
    path.write_bytes(b"reviewed receipt")
    identity = {"git_commit": "a" * 40, "source_tree_sha256": "b" * 64, "manifest_sha256": "c" * 64}
    manifest = {
        "scope": "mujoco_iql", "status": "mujoco_complete", "formal_episodes": {"completed": 6500},
        "evidence": {**identity, "execution_receipt_sha256": sha256(path.read_bytes()).hexdigest()},
    }
    monkeypatch.setattr(run_e4, "reviewed_json", lambda *_: (manifest, "d" * 64))
    checkout = ("e" * 40, "f" * 64)
    assert run_e4.verified_checkout("iql", identity, checkout, tmp_path, path)
    assert not run_e4.verified_checkout("maniskill_dp", identity, checkout, tmp_path, path)
    path.write_bytes(b"altered receipt")
    assert not run_e4.verified_checkout("iql", identity, checkout, tmp_path, path)


def outcome(returns):
    return {"episode_seeds": [3, 100006], "episode_lengths": [2, 2], "returns": returns,
            "successes": [1, 1], "successes_at_end": [1, 1], "success_occupancies": [0.5, 0.5],
            "episode_success_steps": [[False, True], [False, True]]}


def test_exact_fields_checks_float_bytes_and_dp_step_sequences():
    left = outcome([1.0, -0.0])
    assert all(run_e4.exact_fields(left, left, 2, dp=True, steps=True).values())
    right = outcome([1.0, 0.0])
    right["episode_success_steps"][1] = [True, False]
    different = run_e4.exact_fields(left, right, 2, dp=True, steps=True)
    assert {field for field, equal in different.items() if not equal} == {"returns", "episode_success_steps"}
    assert all(run_e4.exact_fields(left, right, 1, dp=True, steps=True).values())


def test_missing_success_steps_fails_task_preflight():
    left = outcome([1.0, 2.0])
    right = {key: value for key, value in left.items() if key != "episode_success_steps"}
    with pytest.raises(ValueError, match="episode_success_steps"):
        flags = run_e4.exact_fields(left, right, 2, dp=True, steps=True)
        run_e4.require_exact(flags, "StackCube repeat")


@pytest.fixture
def fake_session(tmp_path, monkeypatch):
    gpu = {"name": "Tesla T4", "memory.total": "15360", "driver_version": "580.82.07"}
    packages = {"torch": "2.8.0+cu128"}
    task = "walker2d"
    runs = [
        {"run_id": method, "task": task, "session": "iql", "seed": 101,
         "scenarios": [scene], "method_id": method, "eval_episodes": 2}
        for method, scene in (("direct", run_e4.CLEAN), ("upper_quantile", run_e4.CLEAN),
                              ("full_hazard", "fixed_delay_8"))
    ]
    plan = {
        "hardware_gates": {"iql": {"run_id": "hardware", "reference": dict(gpu=gpu, package_versions=packages)}},
        "tasks": {task: {"session": "iql"}}, "repeat_gates": {task: {"run_id": "repeated"}},
        "runs": runs, "seeds": [101],
    }
    monkeypatch.setattr(run_e4, "load_plan", lambda *_a, **_k: (plan, "d" * 64))
    monkeypatch.setattr(run_e4, "gpu_fingerprint", lambda: gpu)
    monkeypatch.setattr(run_e4, "runtime_versions", lambda _: packages)
    monkeypatch.setattr(run_e4, "source_fingerprint", lambda _: "s" * 64)
    monkeypatch.setattr(run_e4, "git_commit", lambda _: "c" * 40)
    monkeypatch.setattr(run_e4, "lock_batch", lambda _: nullcontext(1))
    monkeypatch.setattr(run_e4, "bind_inputs", lambda _, rows: {row["run_id"]: {} for row in rows})
    monkeypatch.setattr(run_e4, "evaluator_environment", lambda *_: {})
    monkeypatch.setattr(run_e4, "verify_hardware", lambda *_: {"status": "passed"})
    monkeypatch.setattr(run_e4, "verify_repeats", lambda *_: {"task": {"status": "passed"}})
    monkeypatch.setattr(run_e4, "require_hash", lambda *_: None)
    args = Namespace(session="iql", project_root=tmp_path, reference=tmp_path, outputs=tmp_path / "runs",
                     python=Path("python"), manifest=tmp_path / "manifest.json", maniskill_root=None)
    return args


def test_hardware_failure_never_runs_formal_config(fake_session, monkeypatch):
    def failed(*_):
        raise ValueError("bitwise gate")
    def forbidden(*_):
        pytest.fail("a formal configuration ran before hardware preflight")
    monkeypatch.setattr(run_e4, "verify_hardware", failed)
    monkeypatch.setattr(run_e4, "run_one", forbidden)
    with pytest.raises(ValueError, match="bitwise gate"):
        run_e4.run_session(fake_session)
    receipt = run_e4.read_json(fake_session.outputs / "iql/execution_receipt.json")
    assert receipt["phase"] == "failed" and not receipt["runs"]


def test_clean_gate_precedes_delayed_evaluation(fake_session, monkeypatch):
    calls = []
    def scripted(_args, item, _identity, _path, _inputs, _fd, _env):
        calls.append(item["run_id"])
        return {scene: outcome([1.0, 2.0]) for scene in item["scenarios"]}, "b" * 64
    monkeypatch.setattr(run_e4, "run_one", scripted)
    path = run_e4.run_session(fake_session)
    receipt = run_e4.read_json(path)
    assert calls == ["direct", "upper_quantile", "full_hazard"]
    assert receipt["phase"] == "complete" and all(receipt["clean_checks"]["walker2d:101"].values())


def test_clean_failure_stops_before_delayed_evaluation(fake_session, monkeypatch):
    calls = []
    def scripted(_args, item, _identity, _path, _inputs, _fd, _env):
        calls.append(item["run_id"])
        return {run_e4.CLEAN: outcome([1.0, float(len(calls))])}, "b" * 64
    monkeypatch.setattr(run_e4, "run_one", scripted)
    with pytest.raises(ValueError, match="F3 clean equivalence"):
        run_e4.run_session(fake_session)
    assert calls == ["direct", "upper_quantile"]
