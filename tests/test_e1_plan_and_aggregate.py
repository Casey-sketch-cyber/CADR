import csv
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return (
        importlib.import_module("prepare_e1"),
        importlib.import_module("aggregate_e1_offsets"),
    )


def test_plan_preserves_the_reviewed_p2a_config_and_pairing(modules, tmp_path):
    plan, _ = modules
    manifest = plan.prepare(ROOT, tmp_path)
    p2a = plan.archived_json(ROOT / plan.P2A_PLAN, plan.P2A_PLAN_SHA256)
    original = {entry["training_seed"]: entry for entry in p2a["batches"] if entry["task"] == "hopper"}
    assert manifest["new_episodes"] == 320
    assert manifest["scenarios"] == ["fixed_delay_2", "drifting_to_long_delay"]
    assert [(run["seed"], run["offset"]) for run in manifest["runs"]] == [
        (seed, offset) for seed in (101, 102) for offset in (-2, -1, 1, 2)
    ]
    for run in manifest["runs"]:
        batch = original[run["seed"]]
        baseline = plan.source_config(ROOT, batch)
        config = json.loads((tmp_path / run["config"]).read_bytes())
        assert run["inputs"] == batch["inputs"]
        assert config == dict(
            baseline,
            scenarios=[scene for scene in baseline["scenarios"] if scene["name"] in run["scenarios"]],
            experiment_series="ablation_v2_e1_hopper",
            oracle_age_offset=run["offset"], oracle_age_offset_start="first_arrival",
            include_cadr_oracle_age=False,
            evaluation_methods=["cadr_oracle_age_offset"], required_methods=["cadr_oracle_age_offset"],
        )
    assert plan.load_plan(tmp_path / "manifest.json")[0] == manifest
    assert plan.prepare(ROOT, tmp_path) == manifest


def test_plan_rejects_tampered_config_bytes_and_held_out_seeds(modules, tmp_path):
    plan, _ = modules
    manifest = plan.prepare(ROOT, tmp_path)
    path = tmp_path / "manifest.json"
    manifest["runs"][0]["seed"] = 103
    pristine = path.read_bytes()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="reviewed plan"):
        plan.load_plan(path)
    path.write_bytes(pristine)
    config = tmp_path / manifest["runs"][0]["config"]
    config.write_bytes(config.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        plan.load_plan(path)


def scenario_result(aggregator, config, scene, offset, seed):
    is_fixed = scene == "fixed_delay_2"
    length = 2 if seed == 101 else 3
    steps = length * 20
    eligible = (10 if seed == 101 else 30) if is_fixed else 0
    clipped = 10 if eligible == 30 else 0
    counters = {
        "decision_steps": steps, "offset_eligible_steps": eligible,
        "offset_gated_off_steps": steps - eligible,
        "effective_offset_sum": offset * (eligible - clipped), "fully_clipped_steps": clipped,
    }
    return {
        "scenario": scene, "method": aggregator.METHOD, "privileged_selected_age": True,
        "episodes": 20, "episode_seeds": aggregator.expected_episode_seeds(config),
        "episode_lengths": [length] * 20,
        "returns": [float(offset * (seed - 100))] * 20,
        "age_offset_diagnostics": {**counters, **aggregator.eligible_rates(counters)},
    }


@pytest.fixture
def staged(modules, tmp_path):
    plan_module, aggregator = modules
    manifest_path = tmp_path / "plan" / "manifest.json"
    manifest = plan_module.prepare(ROOT, manifest_path.parent)
    _, manifest_hash = plan_module.load_plan(manifest_path)
    baseline = next(
        row for row in aggregator.load_public_evidence()["batches"]
        if row["task"] == "hopper" and row["training_seed"] == 101
    )
    identity = {
        "manifest_sha256": manifest_hash,
        "git_commit": "a" * 40, "source_tree_sha256": "b" * 64,
        "gpu": {
            "name": baseline["gpu_model"], "memory.total": baseline["gpu_memory_mib"],
            "driver_version": baseline["driver"], "uuid": "private-gpu-uuid",
        },
        "package_versions": baseline["package_versions"],
    }
    outputs = tmp_path / "runs"
    digests = {}
    for run in manifest["runs"]:
        run_id, seed, offset = run["run_id"], run["seed"], run["offset"]
        run_dir = outputs / run_id
        run_dir.mkdir(parents=True)
        config = json.loads((manifest_path.parent / run["config"]).read_bytes())
        summary = {
            "deployment_parameter_updates": False,
            "evaluation_methods": [aggregator.METHOD],
            "included_privileged_cadr_oracle_age_offset": True,
            "information_boundary": "privileged_selected_age_evaluation_only",
            "oracle_age_offset": offset, "oracle_age_offset_start": "first_arrival",
            "local_source_provenance": {"tree_sha256": identity["source_tree_sha256"]},
            "runtime": {
                "device": baseline["gpu_model"], "torch": baseline["torch"], "cuda": baseline["cuda"],
                "dynamics_rollout_dtype": "float32",
            },
            "private_source_path": "/content/research-private",
            "evaluations": {
                scene: {aggregator.METHOD: scenario_result(aggregator, config, scene, offset, seed)}
                for scene in manifest["scenarios"]
            },
        }
        summary_path = run_dir / "summary.json"
        aggregator.write_json(summary_path, summary)
        _, digest = aggregator.load_json(summary_path)
        digests[run_id] = {"episodes": 40, "summary_sha256": digest}
    aggregator.write_json(outputs / "execution_receipt.json", {
        "schema_version": 1, "phase": "complete", "identity": identity, "run_summaries": digests,
    })
    return manifest_path, manifest, outputs, tmp_path / "publish"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_aggregate_keeps_episode_pairs_and_weights_only_eligible_steps(modules, staged):
    _, aggregator = modules
    manifest_path, _, outputs, destination = staged
    evidence = aggregator.aggregate(manifest_path, outputs, destination)
    assert evidence["new_episodes"] == 320
    assert {path.name for path in destination.iterdir()} == {
        "absolute.csv", "paired.csv", "offset_diagnostics.csv", "manifest.json", "report.md",
    }
    serialized = (destination / "manifest.json").read_text(encoding="utf-8")
    assert "private-gpu-uuid" not in serialized and "/content" not in serialized
    assert len(read_rows(destination / "absolute.csv")) == 8
    pairs = read_rows(destination / "paired.csv")
    assert len(pairs) == 4
    assert pairs[0]["mean"] == "-3.0" and pairs[0]["seed101_mean"] == "-2.0" and pairs[0]["seed102_mean"] == "-4.0"
    diagnostics = read_rows(destination / "offset_diagnostics.csv")
    first = next(row for row in diagnostics if row["scenario"] == "fixed_delay_2" and row["offset"] == "2")
    assert first["decision_steps"] == "100" and first["offset_eligible_steps"] == "40"
    assert float(first["mean_applied_offset"]) == pytest.approx(1.5)
    assert float(first["fully_clipped_fraction"]) == pytest.approx(0.25)
    no_eligible = next(row for row in diagnostics if row["scenario"] == "drifting_to_long_delay")
    assert no_eligible["offset_eligible_steps"] == "0"
    assert no_eligible["mean_applied_offset"] == no_eligible["fully_clipped_fraction"] == ""


@pytest.mark.parametrize(("mutation", "reason"), [
    ("digest", "SHA-256 mismatch"),
    ("episode_order", "invalid episode identity"),
    ("eligible_rate", "invalid E1 eligible-step rate"),
])
def test_aggregate_rejects_changed_hashes_pairing_and_eligible_rates(modules, staged, mutation, reason):
    _, aggregator = modules
    manifest_path, manifest, outputs, destination = staged
    run_id = manifest["runs"][0]["run_id"]
    summary_path = outputs / run_id / "summary.json"
    summary, _ = aggregator.load_json(summary_path)
    result = summary["evaluations"]["fixed_delay_2"][aggregator.METHOD]
    if mutation == "digest":
        summary_path.write_bytes(summary_path.read_bytes() + b"\n")
    else:
        if mutation == "episode_order":
            result["episode_seeds"].reverse()
        elif mutation == "eligible_rate":
            result["age_offset_diagnostics"]["fully_clipped_fraction"] = 0.5
        aggregator.write_json(summary_path, summary)
        receipt_path = outputs / "execution_receipt.json"
        receipt, _ = aggregator.load_json(receipt_path)
        receipt["run_summaries"][run_id]["summary_sha256"] = aggregator.load_json(summary_path)[1]
        aggregator.write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match=reason):
        aggregator.aggregate(manifest_path, outputs, destination)
    assert not destination.exists()
