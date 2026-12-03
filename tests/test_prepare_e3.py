from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results/revision/E3/plan/manifest.json"


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("prepare_e3")


def test_frozen_worklist_uses_only_holdout_seeds(generator):
    plan, digest = generator.load_plan(PLAN, ROOT)
    assert digest == sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    selection = plan["selection"]
    assert (selection["tau"], selection["alpha"]) == (12, 0.9)
    assert selection["sha256"] == generator.E2_SELECTION_SHA256
    assert plan["holdout_seeds"] == [103, 104, 105]
    assert plan["selection_seeds"] == [101, 102]
    assert (len(plan["scenarios"]), plan["eval_episodes"], plan["eval_seed"]) == (12, 20, 31000001)
    assert (plan["new_episodes"], plan["p2a_reference_episodes"], plan["e2_reference_episodes"]) == (2880, 6480, 1440)
    methods = {("upper_quantile", 12, 0.9), ("ack_map_hazard", 48, None),
               ("full_hazard", 12, None), ("ack_map_hazard", 12, None)}
    assert len(plan["runs"]) == len({run["run_id"] for run in plan["runs"]}) == 12
    assert {(run["seed"], run["method_id"], run["tau"], run["alpha"]) for run in plan["runs"]} == {
        (seed, *method) for seed in (103, 104, 105) for method in methods
    }
    for run in plan["runs"]:
        config = json.loads((PLAN.parent / run["config"]).read_bytes())
        assert [scene["name"] for scene in config["scenarios"]] == run["scenarios"] == plan["scenarios"]
        assert config["seed"] == run["seed"]
        assert config["posterior_decay_time"] == run["tau"]
        if run["method_id"] == "upper_quantile":
            assert config["age_decision_rule"] == "upper_quantile"
            assert config["aggregation"] == "action_mean"
            assert config["age_quantile"] == run["alpha"]
        elif run["method_id"] == "ack_map_hazard":
            assert config["age_decision_rule"] == config["aggregation"] == "map"
        else:
            assert config["age_decision_rule"] == "posterior_mean"


def test_archive_inventory_keeps_selection_and_holdout_distinct(generator):
    plan, _ = generator.load_plan(PLAN, ROOT)
    baselines = {"in_order_age", "full_hazard", "full_legacy", "cadr_oracle_age", "direct"}
    holdout = {(ref["seed"], ref["method_id"]) for ref in plan["references"] if ref["seed"] >= 103}
    selection = {(ref["seed"], ref["method_id"]) for ref in plan["references"] if ref["seed"] <= 102}
    assert holdout == {(seed, method) for seed in (103, 104, 105) for method in baselines}
    assert selection == {(seed, method) for seed in (101, 102) for method in baselines | {"ack_map_hazard"}}
    assert all(ref["tau"] == 48 for ref in plan["references"] if ref["method_id"] in {"ack_map_hazard", "full_hazard"})
    assert {(ref["seed"], ref["method_id"], ref["tau"], ref["alpha"]) for ref in plan["e2_references"]} == {
        (seed, method, 12, alpha) for seed in (101, 102)
        for method, alpha in (("upper_quantile", 0.9), ("full_hazard", None), ("ack_map_hazard", None))
    }
    preflight = plan["preflight"]
    ref = next(row for row in plan["references"] if (row["seed"], row["method_id"]) == (103, "in_order_age"))
    p2a = generator.archived_json(ROOT / generator.P2A_PLAN, generator.P2A_PLAN_SHA256)
    batch = next(row for row in p2a["batches"] if row["batch_id"] == ref["batch_id"])
    template = generator.archived_json(ROOT / batch["source_config"], batch["source_config_sha256"])
    archive_config, _ = generator.archived_method(template, batch, ref["method_id"])
    config = json.loads((PLAN.parent / preflight["config"]).read_bytes())
    assert config == dict(archive_config, scenarios=[
        scene for scene in archive_config["scenarios"] if scene["name"] == "fixed_delay_8"
    ])
    assert preflight["run_id"] == "hopper_seed103_in_order_age_preflight"
    assert preflight["inputs"] == ref["inputs"]
    assert preflight["scenarios"] == ["fixed_delay_8"]
    assert plan["preflight_episodes"] == 20
    assert preflight["run_id"] not in {run["run_id"] for run in plan["runs"]}


def test_tampered_selection_is_rejected_before_plan_creation(generator, tmp_path):
    selection_path = tmp_path / generator.E2_SELECTION
    selection_path.parent.mkdir(parents=True)
    selection = json.loads((ROOT / generator.E2_SELECTION).read_bytes())
    selection["selected"]["alpha"] = 0.75
    selection_path.write_text(json.dumps(selection), encoding="utf-8")

    with pytest.raises(ValueError, match="digest differs"):
        generator.prepare(tmp_path, tmp_path / "e3")
    assert not (tmp_path / "e3").exists()


def test_tampered_holdout_config_is_rejected(generator, tmp_path):
    plan = generator.prepare(ROOT, tmp_path)
    config_path = tmp_path / plan["runs"][0]["config"]
    config = json.loads(config_path.read_bytes())
    config["age_quantile"] = 0.75
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="digest differs"):
        generator.load_plan(tmp_path / "manifest.json", ROOT)
