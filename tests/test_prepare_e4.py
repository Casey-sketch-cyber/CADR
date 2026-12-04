from collections import Counter
from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results/revision/E4/plan/manifest.json"


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("prepare_e4")


def test_frozen_e4_matrix_and_clean_partition(generator):
    plan, digest = generator.load_plan(PLAN, ROOT)
    assert digest == sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert plan["stage"] == "e4"
    assert plan["seeds"] == [101, 102, 103, 104, 105]
    assert (plan["selection"]["tau"], plan["selection"]["alpha"]) == (12, 0.9)
    assert plan["selection"]["sha256"] == generator.E2_SELECTION_SHA256
    assert len({row["run_id"] for row in plan["runs"]}) == len(plan["runs"]) == 105
    counts = Counter()
    cells = set()
    for index, run in enumerate(plan["runs"]):
        scenario_cell = {(run["task"], run["seed"], run["method_id"], scene) for scene in run["scenarios"]}
        assert cells.isdisjoint(scenario_cell)
        cells.update(scenario_cell)
        counts[run["task"]] += len(scenario_cell) * run["eval_episodes"]
        if index < 30:
            assert run["scenarios"] == ["clean_delay_0"]
            assert run["method_id"] in {"direct", "upper_quantile"}
        else:
            assert run["scenarios"] != ["clean_delay_0"]
    assert counts == {"walker2d": 4000, "halfcheetah": 2500, "stackcube": 1100}
    assert sum(counts.values()) == plan["new_episodes"] == 7600
    assert cells == {
        (task, seed, method, scenario) for task, spec in plan["tasks"].items()
        for seed in plan["seeds"] for scenario, methods in spec["scenario_methods"].items()
        for method in methods
    }
    assert plan["tasks"]["stackcube"]["scenario_methods"]["clean_delay_0"] == ["direct", "upper_quantile"]
    assert plan["tasks"]["stackcube"]["primary_metric"] == "mean_success_occupancy"


def test_configs_preserve_legacy_tau_and_frozen_checkpoints(generator):
    plan, configs = generator.reviewed_plan(ROOT)
    for row in plan["runs"]:
        config = configs[row["run_id"]]
        task = row["task"]
        assert (config["seed"], config["eval_episodes"], config["eval_seed"]) == (
            row["seed"], row["eval_episodes"], row["eval_seed"],
        )
        assert [item["name"] for item in config["scenarios"]] == row["scenarios"]
        assert {item["role"] for item in row["inputs"]} == {"policy", "dynamics", "dataset", "dataset_metadata"}
        assert all(len(item["sha256"]) == 64 for item in row["inputs"])
        assert config["evaluation_methods"] == [row["evaluation_key"]]
        assert config["required_methods"] == [row["evaluator_method"]]
        assert row["measure_controller_timing"] is (row["seed"] == 101 and task in {"walker2d", "stackcube"})
        assert row["record_success_steps"] is (task == "stackcube" and row["scenarios"] == ["clean_delay_0"])
        if task == "stackcube":
            assert config["act_horizon"] == config["cadr_act_horizon"] == 8
        if row["method_id"] == "upper_quantile":
            assert config["age_posterior"] == "hazard"
            assert config["age_decision_rule"] == "upper_quantile"
            assert config["aggregation"] == "action_mean"
            assert row["tau"] == config["posterior_decay_time"] == 12
            assert row["alpha"] == config["age_quantile"] == 0.90
            assert row["evaluation_key"] == ("cadr_dp_upper_quantile_a90" if task == "stackcube" else "cadr")
        else:
            assert row["tau"] == config["posterior_decay_time"] == plan["tasks"][task]["legacy_tau"]


def test_both_preflight_layers_are_separate_and_archive_slices_are_exact(generator):
    plan, configs = generator.reviewed_plan(ROOT)
    archive = generator.archived_json(ROOT / generator.P2A_PLAN, plan["p2a_plan_sha256"])
    runs = {row["run_id"] for row in plan["runs"]}
    gates = plan["hardware_gates"]
    assert set(gates) == {"iql", "maniskill_dp"}
    for session, spec in (("iql", ("hopper", 103, 20)), ("maniskill_dp", ("pickcube", 101, 2))):
        row = gates[session]
        assert (row["task"], row["seed"], row["eval_episodes"]) == spec
        assert row["run_id"] not in runs
        assert row["method_id"] == "in_order_age" and row["scenarios"] == ["fixed_delay_8"]
        reference = row["reference"]
        batch = next(batch for batch in archive["batches"] if batch["batch_id"] == reference["batch_id"])
        assert reference["inputs"] == row["inputs"] == batch["inputs"]
        template = generator.archived_json(ROOT / batch["source_config"], batch["source_config_sha256"])
        original, _ = generator.method_settings(template, row["task"], row["method_id"])
        assert generator.canonical_digest(original) == reference["config_sha256"]
        assert configs[row["run_id"]] == dict(
            original, eval_episodes=spec[2],
            scenarios=[item for item in original["scenarios"] if item["name"] == "fixed_delay_8"],
        )
    for task, scene in (("walker2d", "fixed_delay_8"), ("halfcheetah", "drifting_to_long_delay"),
                        ("stackcube", "fixed_delay_4")):
        row = plan["repeat_gates"][task]
        assert (row["seed"], row["method_id"], row["scenarios"], row["eval_episodes"]) == (
            101, "in_order_age", [scene], 2,
        )
        assert row["run_id"] not in runs
        assert row["record_success_steps"] is (task == "stackcube")


def test_changed_clean_configuration_is_rejected(generator, tmp_path):
    plan = generator.prepare(ROOT, tmp_path)
    target = tmp_path / plan["runs"][0]["config"]
    config = json.loads(target.read_bytes())
    config["eval_seed"] += 1
    target.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="digest differs"):
        generator.load_plan(tmp_path / "manifest.json", ROOT)
