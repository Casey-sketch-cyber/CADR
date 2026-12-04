"""Check the E4 preflight and clean gate without running a simulator."""

from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

import pytest

import run_e4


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
