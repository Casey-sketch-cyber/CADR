from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results/revision/E2/plan/manifest.json"


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("prepare_e2")


def test_committed_plan_preserves_the_reviewed_grid_and_archive_pairing(generator):
    plan, digest = generator.load_plan(PLAN, ROOT)
    assert digest == sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert (plan["new_episodes"], plan["reference_episodes"], plan["eval_episodes"], plan["eval_seed"]) == (
        5280, 480, 20, 31000001,
    )
    assert plan["decision_scenarios"] == [
        "drifting_to_long_delay", "markov_switching", "ood_support_shift", "ood_changepoint",
    ]
    assert plan["selection_rule"]["tie_break"] == ["larger_alpha", "larger_tau"]
    expected = [("upper_quantile", tau, alpha) for tau in (8, 12, 48) for alpha in (0.75, 0.9, 0.95)]
    expected += [("ack_map_hazard", 12, None), ("full_hazard", 12, None)]
    archived, manifest = generator.reviewed_plan(ROOT)
    assert plan == archived
    for ref in plan["references"]:
        assert ref["method_id"] == "in_order_age"
        assert ref["evaluation_key"] == "cadr"
        assert ref["evaluator_method"] == "cadr_iql_ablation_in_order_age"
        assert ref["gpu"] == {"name": "Tesla T4", "memory.total": "15360", "driver_version": "580.82.07"}
        runs = [run for run in plan["runs"] if run["seed"] == ref["seed"]]
        assert [(run["method_id"], run["tau"], run["alpha"]) for run in runs] == expected
        for run in runs:
            assert run["inputs"] == ref["inputs"]
            config = manifest[run["run_id"]]
            assert [scene["name"] for scene in config["scenarios"]] == run["scenarios"] == plan["scenarios"]
            assert config["evaluation_methods"] == ["cadr"]
            assert config["required_methods"] == [run["evaluator_method"]]
            assert config["posterior_decay_time"] == run["tau"]
            assert config["age_posterior"] == "hazard" and config["use_content_conditioning"]
            assert not config["include_cadr_oracle_age"]
            if run["method_id"] == "upper_quantile":
                assert config["aggregation"] == "action_mean" and config["age_quantile"] == run["alpha"]
            elif run["method_id"] == "ack_map_hazard":
                assert config["aggregation"] == "map" and config["age_decision_rule"] == "map"
            else:
                assert config["age_decision_rule"] == "posterior_mean"


def test_changed_config_is_rejected(generator, tmp_path):
    plan = generator.prepare(ROOT, tmp_path)
    target = tmp_path / plan["runs"][0]["config"]
    config = json.loads(target.read_bytes())
    config["age_quantile"] = 0.8
    target.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="digest differs"):
        generator.load_plan(tmp_path / "manifest.json", ROOT)
