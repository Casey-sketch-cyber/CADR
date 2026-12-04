import importlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "revision"))
    return [importlib.import_module(name) for name in ("prepare_e5", "audit_e5_traces", "e5_pairing", "aggregate_e5")]


def test_reviewed_plan_freezes_only_the_ten_trace_cases_and_two_gates(modules, tmp_path):
    prepare, _, _, _ = modules
    plan = prepare.prepare(ROOT, tmp_path)
    loaded, _ = prepare.load_plan(tmp_path / "manifest.json", ROOT)
    assert loaded == plan
    assert len(plan["runs"]) == 20 and plan["new_episodes"] == 4_000
    assert [pin["trace_id"] for pin in plan["traces"]] == list(prepare.TRACE_IDS)
    assert plan["selection"]["tau"] == 12 and plan["selection"]["alpha"] == 0.9
    assert {item["method_id"] for item in plan["runs"]} == set(prepare.METHODS)
    assert all(item["scenarios"] == list(prepare.SCENARIOS) for item in plan["runs"])
    assert plan["hardware_preflight"]["seed"] == 103
    assert plan["hardware_preflight"]["scenarios"] == ["fixed_delay_8"]
    repeat = plan["task_preflights"]
    assert {item["seed"] for item in repeat} == {101}
    assert {item["config_sha256"] for item in repeat} == {repeat[0]["config_sha256"]}
    assert all(item["scenarios"] == ["wifi_gateway_native"] for item in repeat)


def test_audit_uses_duration_weights_and_distinguishes_cap_causes(modules):
    _, audit, _, _ = modules
    plan = {"max_delay": 32, "control_period_ms": 50.0, "one_way_factor": 0.5, "trace_scales": {"native": 1}}
    pin = {"trace_id": "5g_example", "sha256": "a" * 64}
    rows = [
        {"rtt_ms": "50", "duration_steps": "6", "is_inferred_outage": "0", "delay_steps_x1": "0"},
        {"rtt_ms": "3300", "duration_steps": "1", "is_inferred_outage": "0", "delay_steps_x1": "32"},
        {"rtt_ms": "3400", "duration_steps": "1", "is_inferred_outage": "0", "delay_steps_x1": "32"},
        {"rtt_ms": "", "duration_steps": "2", "is_inferred_outage": "1", "delay_steps_x1": "32"},
    ]
    row = audit.summarize_trace(rows, pin, "native", plan)
    assert row["control_steps"] == 10
    assert (row["p50_delay_steps"], row["p95_delay_steps"], row["p99_delay_steps"], row["max_delay_steps"]) == (0, 32, 32, 32)
    assert (
        row["pct_delay_zero"], row["pct_delay_at_cap"], row["pct_at_cap_measured_exact"],
        row["pct_at_cap_measured_clipped"], row["pct_at_cap_inferred_5g_gap"], row["pct_at_cap_failed_wifi_probe"],
    ) == ("60.000000", "40.000000", "10.000000", "10.000000", "20.000000", "0.000000")
    probe = {"rtt_ms": "", "is_inferred_outage": "1", "success": "0"}
    assert audit.cap_cause(probe, 32, 4, plan, wifi=True) == "failed_probe"
    assert audit.cap_cause({"rtt_ms": "60", "is_inferred_outage": "0"}, 2, 4, plan, wifi=False) is None


def test_audit_reordering_matches_channel_fifo_ties_and_wrap(modules):
    _, audit, _, _ = modules
    assert audit.out_of_order([1, 0], [1, 1], 2) == 0
    assert audit.out_of_order([2, 0], [1, 1], 2) == 1
    assert audit.out_of_order([0, 2], [1, 1], 2) == 1


def test_repeat_gate_requires_bitwise_raw_returns(modules):
    _, _, pairing, _ = modules
    left = {"episode_seeds": [1, 2], "episode_lengths": [10, 20], "returns": [0.0, 3.0]}
    assert all(pairing.match_episodes(left, dict(left), 2).values())
    with pytest.raises(ValueError, match="returns_bitwise_equal"):
        pairing.match_episodes(left, dict(left, returns=[-0.0, 3.0]), 2)


def test_e5_requires_all_three_prespecified_conditions_and_reports_equal_trace_mean(modules):
    prepare, _, _, aggregate = modules
    scores = {}
    base = {"direct": 0.0, "full_hazard": 1.0, "in_order_age": 2.0, "upper_quantile": 5.0}
    for seed in prepare.SEEDS:
        for method, mean in base.items():
            for trace_index, trace in enumerate(prepare.TRACE_IDS):
                for scale in prepare.SCALES:
                    shift = trace_index if method == "upper_quantile" else 0
                    scores[seed, method, f"{trace}_{scale}"] = np.full(prepare.EVAL_EPISODES, mean + shift)
    tables, decision = aggregate.build_tables(scores)
    assert decision["passed"]
    assert (len(tables["absolute"]), len(tables["paired_by_trace"]), len(tables["paired_by_scale"])) == (40, 60, 12)
    row, = (row for row in tables["paired_by_scale"]
            if (row["scale"], row["method"], row["baseline"]) == ("native", "upper_quantile", "direct"))
    assert row["mean_raw_return"] == 7.0
    failures = [
        ("paired_by_scale", {"scale": "native", "baseline": "direct"}, "ci95_low", 0.0,
         "upper_quantile_vs_direct_positive_both_scales"),
        ("paired_by_trace", {"scenario": "wifi_gateway_native", "baseline": "in_order_age"}, "ci95_high", -100.01,
         "upper_quantile_vs_in_order_no_harm"),
        ("paired_by_scale", {"scale": "x4", "baseline": "full_hazard"}, "ci95_low", 0.0,
         "upper_quantile_vs_full_hazard_tau48_positive_x4"),
    ]
    for table, keys, field, value, hypothesis in failures:
        row, = (row for row in tables[table]
                if row["method"] == "upper_quantile" and all(row[key] == expected for key, expected in keys.items()))
        old, row[field] = row[field], value
        result = aggregate.decision_for(tables["paired_by_trace"], tables["paired_by_scale"])
        assert not result["passed"] and not result[hypothesis]["passed"]
        if field == "ci95_high":
            row[field] = -100.0
            assert aggregate.decision_for(tables["paired_by_trace"], tables["paired_by_scale"])["passed"]
        row[field] = old
