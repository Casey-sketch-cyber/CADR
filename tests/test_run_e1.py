"""Exercise the E1 dynamics artifact boundary with an isolated subprocess fixture."""

from argparse import Namespace
from hashlib import sha256
import importlib
import json
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def runner(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "revision"
    monkeypatch.syspath_prepend(str(scripts))
    module = importlib.import_module("run_e1")
    args = Namespace(project_root=tmp_path, python=Path("python"), plot_deps=None)
    identity = {"source_tree_sha256": "source", "gpu": {"name": "Tesla T4"}}
    return module, args, identity


def test_dynamics_output_is_published_after_verified_run(monkeypatch, tmp_path, runner):
    module, args, identity = runner
    calls = []

    def evaluator(command, **_):
        calls.append(command)
        target = Path(command[command.index("--output") + 1])
        target.mkdir()
        files = {
            "dynamics_horizon_mse.csv": b"table",
            "dynamics_horizon_mse.pdf": b"%PDF-fixture",
        }
        for name, content in files.items():
            (target / name).write_bytes(content)
        proof = {"schema_version": 1, "training_seeds": [101, 102], "maximum_horizon": 16,
                 "package_source_tree_sha256": "source", "runtime": {"device": "Tesla T4"},
                 "outputs": {name: sha256(value).hexdigest() for name, value in files.items()}}
        (target / "dynamics_receipt.json").write_text(json.dumps(proof), encoding="utf-8")

    monkeypatch.setattr(module.subprocess, "run", evaluator)
    module.dynamics_command(args, tmp_path, {"PYTHONPATH": "."}, identity)
    assert (tmp_path / "dynamics/dynamics_horizon_mse.pdf").read_bytes() == b"%PDF-fixture"
    module.dynamics_command(args, tmp_path, {"PYTHONPATH": "."}, identity)
    assert len(calls) == 1
    (tmp_path / "dynamics/dynamics_horizon_mse.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        module.dynamics_command(args, tmp_path, {"PYTHONPATH": "."}, identity)


def test_failed_dynamics_run_leaves_final_location_available(monkeypatch, tmp_path, runner):
    module, args, identity = runner

    def fail(command, **_):
        target = Path(command[command.index("--output") + 1])
        target.mkdir()
        (target / "incomplete.csv").write_text("partial", encoding="utf-8")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(module.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        module.dynamics_command(args, tmp_path, {"PYTHONPATH": "."}, identity)
    assert not (tmp_path / "dynamics").exists()
    assert not list(tmp_path.glob(".e1-dynamics-*"))
