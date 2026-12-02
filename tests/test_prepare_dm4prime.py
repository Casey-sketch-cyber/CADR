from hashlib import sha256
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "results/revision/E2/dm4prime/plan/manifest.json"


@pytest.fixture
def generator(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("prepare_dm4prime")


def test_reviewed_dm4prime_runs_only_slice_exact_archived_configs(generator):
    plan, digest = generator.load_plan(PLAN, ROOT)
    assert digest == sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    assert (plan["stage"], plan["new_episodes"], plan["eval_episodes"], plan["eval_seed"]) == (
        "dm4prime", 120, 20, 31000001,
    )
    assert [(run["seed"], run["scenarios"], run["method_id"]) for run in plan["runs"]] == [
        (seed, [scenario], method)
        for seed in (101, 102)
        for scenario, method in (
            ("clean_delay_0", "direct"), ("fixed_delay_8", "cadr_oracle_age"),
            ("fixed_delay_16", "cadr_oracle_age"),
        )
    ]
    assert plan["e1_dynamics"]["maximum_horizon"] == 16
    assert plan["e1_dynamics"]["dataset_id"] == "mujoco/hopper/medium-v0"
    p2a = generator.archived_json(ROOT / generator.P2A_PLAN, generator.P2A_PLAN_SHA256)
    batches = {row["training_seed"]: row for row in p2a["batches"] if row["task"] == "hopper"}
    refs = {(ref["seed"], ref["method_id"]): ref for ref in plan["references"]}
    assert len(refs) == 4
    for run in plan["runs"]:
        ref = refs[run["seed"], run["method_id"]]
        batch = batches[run["seed"]]
        template = generator.archived_json(ROOT / batch["source_config"], batch["source_config_sha256"])
        config, original = generator.archived_method(template, batch, run["method_id"])
        expected = dict(config, scenarios=[scene for scene in config["scenarios"] if scene["name"] in run["scenarios"]])
        assert json.loads((PLAN.parent / run["config"]).read_bytes()) == expected
        assert ref["config_sha256"] == original["config_sha256"]
        assert run["evaluation_key"] == original["evaluation_key"]
        assert run["evaluator_method"] == expected["required_methods"][0]
        assert run["inputs"] == ref["inputs"] == batch["inputs"]


def test_modified_published_e1_curve_is_rejected(generator, tmp_path):
    p2a = generator.archived_json(ROOT / generator.P2A_PLAN, generator.P2A_PLAN_SHA256)
    batches = {row["training_seed"]: row for row in p2a["batches"] if row["task"] == "hopper"}
    receipt = tmp_path / generator.E1_RECEIPT
    receipt.parent.mkdir(parents=True)
    receipt.write_bytes((ROOT / generator.E1_RECEIPT).read_bytes())
    csv = tmp_path / generator.E1_CSV
    csv.write_bytes((ROOT / generator.E1_CSV).read_bytes() + b"0\n")

    with pytest.raises(ValueError, match="published E1 dynamics evidence"):
        generator.e1_dynamics_evidence(tmp_path, batches)
