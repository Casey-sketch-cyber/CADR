from copy import deepcopy
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def pairing(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "revision"))
    return importlib.import_module("e3_pairing")


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def preflight_case(pairing, tmp_path):
    scenario = pairing.PREFLIGHT_SCENARIO
    seed = pairing.PREFLIGHT_SEED
    method = pairing.REFERENCE_METHOD
    label = "cadr_iql_ablation_in_order_age"
    tree = "a" * 64
    scenarios = [{"name": scenario, "type": "fixed", "delay": 8}]
    config = {"seed": seed, "eval_seed": 31_000_001, "eval_episodes": 20, "scenarios": scenarios}
    result = {
        "scenario": scenario, "method": label, "episodes": 20,
        "episode_seeds": pairing.expected_episode_seeds(config), "episode_lengths": [15] * 20,
        "returns": [0.0] * 20, "privileged_selected_age": False,
    }
    runtime = {"device": "Tesla T4", "cuda": "12.8", "torch": "2.8.0+cu128", "dynamics_rollout_dtype": "float32"}
    policy = {"path": "/content/checkpoint.pt", "sha256": "b" * 64, "size_bytes": 125}
    dynamics = {"path": "/content/dynamics_checkpoint.pt", "sha256": "c" * 64, "size_bytes": 250}
    summary = {
        "evaluation_methods": ["cadr"], "runtime": runtime, "deployment_parameter_updates": False,
        "information_boundary": "delayed_observation_and_revealed_acks_only",
        "base_checkpoint": policy["path"], "dynamics_checkpoint": dynamics["path"],
        "local_source_provenance": {"tree_sha256": tree},
        "evaluations": {scenario: {"cadr": result}},
    }
    manifest, outputs = tmp_path / "manifest.json", tmp_path / "outputs"
    config_path = tmp_path / "preflight.json"
    directory = outputs / "preflight" / "preflight"
    directory.mkdir(parents=True)
    write_json(config_path, config)
    write_json(directory / "config.json", config)
    write_json(directory / "inputs.json", {
        "include_cadr": True, "local_source_provenance": {"tree_sha256": tree},
        "base_checkpoint": policy, "dynamics_checkpoint": dynamics,
    })
    write_json(directory / "summary.json", summary)
    item = {
        "run_id": "preflight", "seed": seed, "scenarios": [scenario], "method_id": method,
        "tau": 48, "alpha": None, "evaluation_key": "cadr", "evaluator_method": label,
        "config": config_path.name, "config_sha256": pairing.load_json(config_path)[1],
        "inputs": [
            {"role": "policy", "sha256": policy["sha256"], "bytes": policy["size_bytes"]},
            {"role": "dynamics", "sha256": dynamics["sha256"], "bytes": dynamics["size_bytes"]},
        ],
    }
    reference = {
        **item, "config": dict(config, scenarios=[*scenarios, {"name": "other_scene"}]),
        "runtime": runtime, "results": {scenario: deepcopy(result)},
        "summary_sha256": "d" * 64, "gpu": {"name": "Tesla T4"},
        "package_versions": {"torch": runtime["torch"]},
    }
    references = ({(seed, method): reference}, {}, {})
    plan = {"preflight": item, "eval_episodes": 20}
    return plan, manifest, outputs, references, directory, tree


@pytest.mark.parametrize(("field", "replacement", "message"), [
    ("episode_seeds", [0] * 20, "invalid pairing"),
    ("episode_lengths", [16] * 20, "episode_lengths_equal"),
    ("returns", [-0.0] * 20, "returns_bitwise_equal"),
    ("privileged_selected_age", True, "information boundary"),
])
def test_preflight_checks_exact_paired_episodes(pairing, preflight_case, field, replacement, message):
    plan, manifest, outputs, references, directory, tree = preflight_case
    proof = pairing.verify_preflight(plan, manifest, outputs, references, source_tree_sha256=tree)
    assert proof["status"] == "passed"
    assert proof["training_seed"] == 103 and proof["episodes"] == 20
    summary_path = directory / "summary.json"
    summary, _ = pairing.load_json(summary_path)
    summary["evaluations"][pairing.PREFLIGHT_SCENARIO]["cadr"][field] = replacement
    write_json(summary_path, summary)
    with pytest.raises(ValueError, match=message):
        pairing.verify_preflight(plan, manifest, outputs, references, source_tree_sha256=tree)


def test_preflight_refuses_a_changed_checkpoint_or_source(pairing, preflight_case):
    plan, manifest, outputs, references, directory, tree = preflight_case
    with pytest.raises(ValueError, match="runtime or source"):
        pairing.verify_preflight(plan, manifest, outputs, references, source_tree_sha256="e" * 64)
    inputs_path = directory / "inputs.json"
    inputs, _ = pairing.load_json(inputs_path)
    inputs["base_checkpoint"]["sha256"] = "e" * 64
    write_json(inputs_path, inputs)
    with pytest.raises(ValueError, match="frozen inputs"):
        pairing.verify_preflight(plan, manifest, outputs, references, source_tree_sha256=tree)


def test_oracle_label_requires_explicit_privilege(pairing, preflight_case):
    plan, _, _, _, directory, _ = preflight_case
    item = dict(plan["preflight"], method_id="cadr_oracle_age", evaluator_method="cadr_oracle_age")
    config, _ = pairing.load_json(directory / "config.json")
    summary, _ = pairing.load_json(directory / "summary.json")
    result = summary["evaluations"][pairing.PREFLIGHT_SCENARIO]["cadr"]
    result.update(method="cadr_oracle_age", privileged_selected_age=True)
    with pytest.raises(ValueError, match="result scope"):
        pairing.read_results(summary, config, item)
    summary["included_privileged_cadr_oracle_age"] = True
    _, returns = pairing.read_results(summary, config, item)
    assert returns[pairing.PREFLIGHT_SCENARIO].tolist() == result["returns"]
