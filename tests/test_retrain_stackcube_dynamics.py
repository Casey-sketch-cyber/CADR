"""Exercise the StackCube retraining guards without loading models or replay data."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import pstdev
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/revision"))
try:
    import retrain_stackcube_dynamics as retrain
finally:
    sys.path.pop(0)


SEEDS = (101, 102, 103, 104, 105)
METRICS = ("validation_mse", "validation_multistep_mse")
SOURCE_SHA = "b" * 64
RUNTIME = {"torch": "2.8.0+cu128", "cuda": "12.8", "gpu": "Tesla T4"}
SPLIT = {
    "method": "whole_episode_random_90_10",
    "training_episodes": 891,
    "validation_episodes": 99,
    "training_transitions": 96591,
    "validation_transitions": 10829,
}


def write_json(path, value):
    data = (json.dumps(value, sort_keys=True) + "\n").encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def test_config_binds_the_complete_archived_v1_payload():
    for seed in SEEDS:
        path = ROOT / "configs" / f"generated_formal_v1_stackcube_synthetic_seed{seed}.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        retrain.verify_config(original, deepcopy(original), seed)

    modified = deepcopy(original)
    modified["scenarios"][0]["delay"] = 1
    with pytest.raises(ValueError):
        retrain.verify_config(original, modified, seed)
    with pytest.raises(ValueError):
        retrain.verify_config(original, original, seed + 1)

    changed_training = {**original, "dynamics_training_steps": 19999}
    with pytest.raises(ValueError):
        retrain.verify_config(changed_training, changed_training, seed)


@pytest.fixture
def fake_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(retrain, "DATASET_PATH", Path("data/replay.h5"))
    data = tmp_path / retrain.DATASET_PATH
    data.parent.mkdir(parents=True)
    sample, metadata = b"replay fixture", b'{"env":"StackCube-v1"}'
    data.write_bytes(sample)
    data.with_suffix(".json").write_bytes(metadata)
    monkeypatch.setattr(retrain, "CANDIDATE_BYTES", len(sample))
    monkeypatch.setattr(retrain, "CANDIDATE_SHA256", sha256(sample).hexdigest())
    monkeypatch.setattr(retrain, "METADATA_SHA256", sha256(metadata).hexdigest())
    return data


def test_candidate_verification_pins_both_files(tmp_path, fake_candidate):
    retrain.verify_candidate(tmp_path)
    fake_candidate.write_bytes(b"replay Fixture")
    with pytest.raises(ValueError):
        retrain.verify_candidate(tmp_path)


def test_candidate_verification_rejects_metadata_mismatch(tmp_path, fake_candidate):
    fake_candidate.with_suffix(".json").write_bytes(b'{"env":"PickCube-v1"}')
    with pytest.raises(ValueError):
        retrain.verify_candidate(tmp_path)


def test_candidate_verification_requires_the_pinned_byte_count(tmp_path, fake_candidate, monkeypatch):
    monkeypatch.setattr(retrain, "CANDIDATE_BYTES", fake_candidate.stat().st_size + 1)
    with pytest.raises(ValueError):
        retrain.verify_candidate(tmp_path)


def structural_row():
    return {
        "episode_split": dict(SPLIT), "normalization": dict(retrain.NORMALIZATION),
        "state_dim": 48, "action_dim": 4, "training_steps": 20000, "parameters_finite": True,
        "validation_mse": 2.0, "validation_multistep_mse": 2.0, "multistep_rollout_horizon": 8,
        "member_validation_mse": [2.0, 1.0, 1.0, 1.0, 5.0], "ensemble_prediction_mse": 1.0,
    }


def test_structure_allows_member_at_exact_ensemble_prediction_limit():
    retrain.check_structure(structural_row(), SPLIT)


@pytest.mark.parametrize(
    ("key", "value"),
    (
        ("episode_split", {**SPLIT, "training_transitions": 96590, "validation_transitions": 10830}),
        ("normalization", {"state_mean_sha256": "0" * 64, "state_std_sha256": "1" * 64}),
        ("state_dim", 47),
        ("action_dim", 5),
        ("training_steps", 19999),
        ("parameters_finite", False),
        ("multistep_rollout_horizon", 7),
        ("member_validation_mse", [1.5, 1.0, 1.0, 1.0, 5.1]),
        ("member_validation_mse", [1.5, 1.0, 1.0, 1.0, float("inf")]),
        ("member_validation_mse", [1.5, 1.0, 1.0, 1.0]),
    ),
)
def test_structure_rejects_guard_violations(key, value):
    with pytest.raises(ValueError):
        retrain.check_structure({**structural_row(), key: value}, SPLIT)


def test_seed_inspection_rejects_nonfinite_validation_before_loading_models(tmp_path, monkeypatch):
    seed = 101
    config_path = ROOT / "configs" / f"generated_formal_v1_stackcube_synthetic_seed{seed}.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint = tmp_path / retrain.checkpoint_path(seed)
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint")
    write_json(checkpoint.parent / "config.json", config)
    write_json(checkpoint.parent / "dynamics_training.jsonl", {"step": 20000})
    write_json(checkpoint.parent / "summary.json", {
        "base_checkpoint": None, "evaluations": {}, "episode_split": SPLIT,
        "local_source_provenance": {"tree_sha256": SOURCE_SHA},
        "runtime": {"torch": RUNTIME["torch"], "cuda": RUNTIME["cuda"], "device": RUNTIME["gpu"]},
        "dynamics_validation": {
            "deterministic_full_validation_split": True, "deterministic_full_multistep_validation_split": True,
            "validation_transitions_evaluated": 10829, "validation_sequences_evaluated": 10400,
            "validation_rollout_horizon": 8, "validation_mse": float("nan"),
        },
    })

    def unexpected(*args, **kwargs):
        raise AssertionError("nonfinite trainer output must be rejected before opening the replay or constructing a model")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        load=lambda *args, **kwargs: {"config": config, "step": 20000},
    ))
    monkeypatch.setitem(sys.modules, "dt_corl_delay.dynamics", SimpleNamespace(DeltaDynamicsEnsemble=unexpected))
    monkeypatch.setitem(sys.modules, "dt_corl_delay.offline_data", SimpleNamespace(load_offline_transitions=unexpected))

    with pytest.raises(ValueError, match="finite"):
        retrain.inspect_run(
            tmp_path, seed, config, {"multistep_sequences_evaluated": 10400},
            source_sha256=SOURCE_SHA, runtime=RUNTIME,
        )


def gate_rows(new=1.25):
    return {
        seed: {**dict.fromkeys(METRICS, new), "archived": dict.fromkeys(METRICS, 1.0)}
        for seed in SEEDS
    }


def test_quality_gate_uses_inclusive_unrounded_limits():
    result = retrain.quality_gate(gate_rows())
    assert result["passed"] is True
    for metric in METRICS:
        for statistic in ("mean", "max"):
            assert result[metric][statistic] == {
                "value": 1.25, "archived": 1.0, "limit": 1.25, "passed": True,
            }


def test_quality_gate_max_can_fail_even_when_means_pass():
    rows = gate_rows(new=1.0)
    rows[101]["validation_mse"] = 1.26
    result = retrain.quality_gate(rows)
    assert result["passed"] is False
    assert result["validation_mse"]["mean"]["passed"] is True
    assert result["validation_mse"]["max"]["passed"] is False
    assert all(result["validation_multistep_mse"][key]["passed"] for key in ("mean", "max"))


def test_quality_gate_mean_can_fail_even_when_maxima_pass():
    rows = gate_rows(new=1.6)
    for row in rows.values():
        row["validation_mse"] = 0.75
    rows[101]["archived"]["validation_multistep_mse"] = 2.0
    result = retrain.quality_gate(rows)
    assert result["passed"] is False
    assert result["validation_multistep_mse"]["mean"]["limit"] == pytest.approx(1.5)
    assert result["validation_multistep_mse"]["mean"]["passed"] is False
    assert result["validation_multistep_mse"]["max"]["passed"] is True


def test_quality_gate_rejects_missing_seed_and_nonfinite_metric():
    rows = gate_rows()
    missing_seed = dict(rows)
    missing_seed.pop(105)
    with pytest.raises(ValueError):
        retrain.quality_gate(missing_seed)
    rows[105]["validation_multistep_mse"] = float("inf")
    with pytest.raises(ValueError):
        retrain.quality_gate(rows)


def reviewed_fixture(tmp_path, *, status="passed", reviewer="Claude", use_v1_path=False):
    root = tmp_path / retrain.REPORT_DIR
    root.mkdir(parents=True)
    checkpoints = {}
    for seed in SEEDS:
        path = retrain.checkpoint_path(seed)
        if seed == 101 and use_v1_path:
            path = Path("runs/formal_v1_dp_dynamics_stackcube_seed101/dynamics_checkpoint.pt")
        artifact = tmp_path / path
        artifact.parent.mkdir(parents=True)
        payload = f"fake checkpoint {seed}".encode()
        artifact.write_bytes(payload)
        checkpoints[str(seed)] = {
            "path": Path(path).as_posix(), "bytes": len(payload), "sha256": sha256(payload).hexdigest(),
        }

    report_sha = write_json(root / "retrain_summary.json", {
        "schema_version": 1, "stage": "stackcube_v2_retrain", "status": status,
        "quality_gates": {"structure": {"passed": True}, "error": {"passed": True}},
        "seeds": {seed: {"checkpoint": check} for seed, check in checkpoints.items()},
    })
    return write_json(root / "review_lock.json", {
        "schema_version": 1, "stage": "stackcube_v2_retrain", "status": "reviewed",
        "reviewed_by": reviewer, "retrain_summary_sha256": report_sha, "checkpoints": checkpoints,
    })


def test_review_lock_requires_the_reviewed_hash_and_current_v2_bytes(tmp_path):
    digest = reviewed_fixture(tmp_path)
    pins = retrain.load_reviewed_checkpoints(tmp_path, digest)
    assert set(pins) == set(SEEDS)
    assert all(pin["path"] == retrain.checkpoint_path(seed).as_posix() for seed, pin in pins.items())
    with pytest.raises(ValueError):
        retrain.load_reviewed_checkpoints(tmp_path, "0" * 64)

    checkpoint = tmp_path / retrain.checkpoint_path(104)
    checkpoint.write_bytes(b"fake checkpoint 904")
    with pytest.raises(ValueError):
        retrain.load_reviewed_checkpoints(tmp_path, digest)


def test_review_lock_pins_original_summary_bytes(tmp_path):
    digest = reviewed_fixture(tmp_path)
    summary = tmp_path / retrain.REPORT_DIR / "retrain_summary.json"
    summary.write_bytes(summary.read_bytes() + b" ")
    with pytest.raises(ValueError):
        retrain.load_reviewed_checkpoints(tmp_path, digest)


@pytest.mark.parametrize(
    "change", ({"status": "failed"}, {"reviewer": "Codex"}, {"use_v1_path": True}),
)
def test_review_lock_rejects_nonpassing_or_unapproved_replacements(tmp_path, change):
    digest = reviewed_fixture(tmp_path, **change)
    with pytest.raises(ValueError):
        retrain.load_reviewed_checkpoints(tmp_path, digest)


@pytest.fixture
def mocked_host(monkeypatch):
    from dt_corl_delay import provenance

    executions = []

    def check_output(argv, *, text):
        if "rev-parse" in argv:
            return "a" * 40
        if "ls-files" in argv:
            return "scripts/revision/retrain_stackcube_dynamics.py"
        if "status" in argv:
            return ""
        if argv[0] == "nvidia-smi":
            return "Tesla T4, 15360, 580.82.07"
        raise AssertionError(f"unexpected host command: {argv}")

    def run(argv, **kwargs):
        executions.append((argv, kwargs))

    monkeypatch.setattr(retrain, "subprocess", SimpleNamespace(check_output=check_output, run=run))
    monkeypatch.setattr(provenance, "package_source_provenance", lambda: {"tree_sha256": SOURCE_SHA})
    monkeypatch.setattr(provenance, "verify_package_source_unchanged", lambda source: None)
    return executions


def test_bad_candidate_stops_before_launch_and_leaves_failure_receipt(tmp_path, fake_candidate, mocked_host):
    fake_candidate.write_bytes(b"replay Fixture")
    with pytest.raises(ValueError):
        retrain.run(tmp_path)
    assert mocked_host == []
    result = json.loads((tmp_path / retrain.REPORT_DIR / "retrain_summary.json").read_bytes())
    assert result["status"] == "failed"
    assert result["failure"]["phase"] == "input_verification"
    assert result["failure"]["seed"] is None and result["seeds"] == {}


def test_training_orchestration_invokes_only_the_five_original_dynamics_only_configs(
    tmp_path, fake_candidate, mocked_host, monkeypatch,
):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    inputs = {}
    for seed in SEEDS:
        relative = Path("configs") / f"generated_formal_v1_stackcube_synthetic_seed{seed}.json"
        data = (ROOT / relative).read_bytes()
        (tmp_path / relative).write_bytes(data)
        inputs[seed] = (json.loads(data), {"path": relative.as_posix(), "sha256": sha256(data).hexdigest()})
    references = {
        seed: {"episode_split": {"archived": SPLIT}, "checkpoint": {"seed": seed}}
        for seed in SEEDS
    }
    inspections = []

    def inspect(project_root, seed, config, reference, *, source_sha256, runtime):
        assert project_root == tmp_path
        assert source_sha256 == SOURCE_SHA and runtime["gpu"] == "Tesla T4"
        assert config == inputs[seed][0] and reference == references[seed]
        inspections.append(seed)
        row = structural_row()
        errors = row["member_validation_mse"]
        return {
            **row, "final_training_loss": 0.5, "validation_disagreement": 0.25,
            "member_validation_mse_range": [min(errors), max(errors)],
            "member_validation_mse_population_std": pstdev(errors),
            "archived": dict.fromkeys(METRICS, 2.0), "new_to_archived_ratio": dict.fromkeys(METRICS, 1.0),
        }

    monkeypatch.setattr(retrain, "load_references", lambda root: references)
    monkeypatch.setattr(retrain, "training_inputs", lambda root, refs: inputs)
    monkeypatch.setattr(retrain, "validation_runtime", lambda: RUNTIME)
    monkeypatch.setattr(retrain, "version", lambda name: "fixture")
    monkeypatch.setattr(retrain, "inspect_run", inspect)
    result = retrain.run(tmp_path)

    assert len(mocked_host) == 5 and inspections == list(SEEDS) and result["status"] == "passed"
    for seed, (argv, kwargs) in zip(SEEDS, mocked_host, strict=True):
        assert argv == [
            sys.executable, "-B", "-m", "dt_corl_delay.train_cadr", "--dynamics-only",
            "--config", inputs[seed][1]["path"], "--output", str(retrain.checkpoint_path(seed).parent),
        ]
        assert kwargs["cwd"] == tmp_path and kwargs["check"] is True
        assert kwargs["env"]["DT_CORL_PROJECT_ROOT"] == str(tmp_path)
