from hashlib import sha256
import importlib
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def module(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("aggregate_dm4prime")


def episode(module, length, *, terminated=False, truncated=False):
    states = np.arange(length + 1, dtype=np.float32)[:, None]
    actions = np.arange(length, dtype=np.float32)[:, None]
    deviation = actions[:, 0].astype(np.float64)
    return module.Episode(states, actions, states[:-1].copy(), deviation, deviation + 1, terminated, truncated)


def test_early_tail_excludes_time_limits_and_preserves_next_state(module):
    early = episode(module, 37, terminated=True)
    shorter_truncation = episode(module, 40, truncated=True)
    horizon_termination = episode(module, 50, terminated=True)
    early_short = episode(module, 10, terminated=True)
    scopes = module.trajectory_scopes([early, shorter_truncation, horizon_termination, early_short], 50)
    assert len(scopes["full"]) == 4
    tail, short = scopes["early_termination_last32"]
    np.testing.assert_array_equal(tail.observations[:, 0], np.arange(5, 38))
    np.testing.assert_array_equal(tail.actions[:, 0], np.arange(5, 37))
    assert tail.terminations[-1] and not tail.terminations[:-1].any()
    assert len(short.actions) == 10


def test_step_metrics_use_aligned_pre_action_states_and_archived_scales(module):
    item = module.Episode(
        np.array([[3, 2], [5, 2], [200, 500]], dtype=np.float32), np.zeros((2, 1), dtype=np.float32),
        np.array([[2, 0], [2, 1]], dtype=np.float32), np.array([0.3, 0.4]), np.array([0.2, 0.7]), True, False,
    )
    mean, std = np.array([1, 2], dtype=np.float32), np.array([2, 1], dtype=np.float32)
    metrics = module.step_metrics(module.step_samples([item], mean, std))
    assert metrics["reconstruction_l2_mean"] == 1
    assert metrics["policy_action_l2_mean"] == pytest.approx(0.35)
    assert metrics["executed_action_l2_mean"] == pytest.approx(0.45)
    assert metrics["executed_action_l2_p95"] == pytest.approx(0.675)
    assert metrics["state_z_l2_mean"] == 1.5
    assert metrics["state_z_l2_p95"] == pytest.approx(1.95)
    assert metrics["state_z_abs_max"] == 2
    assert all(value is None for value in module.step_metrics(module.step_samples([], mean, std)).values())


def test_open_loop_reuses_disjoint_e1_windows_in_terminal_scope(module, monkeypatch):
    tail = episode(module, 37, terminated=True).tail()
    calls = []
    curve = np.ones((2, 16))

    def scorer(dynamics, observations, actions, mean, std):
        calls.append((observations, actions))
        return curve

    monkeypatch.setattr(module, "score_windows", scorer)
    assert module.open_loop([episode(module, 10)], None, None, None) == (None, 0)
    actual, windows = module.open_loop([tail], None, None, None, align_terminal=True)
    assert actual is curve and windows == 2
    observations, actions = calls[0]
    np.testing.assert_array_equal(observations[..., 0], [np.arange(5, 22), np.arange(21, 38)])
    np.testing.assert_array_equal(actions[..., 0], [np.arange(5, 21), np.arange(21, 37)])
    short = episode(module, 23, terminated=True)
    assert module.open_loop([short], None, None, None, align_terminal=True)[1] == 1
    assert module.open_loop([short], None, None, None)[1] == 1
    np.testing.assert_array_equal(calls[1][0][0, :, 0], np.arange(7, 24))
    np.testing.assert_array_equal(calls[2][0][0, :, 0], np.arange(17))
    assert len(short.actions) == 23


def test_pooled_reports_weight_decisions_and_keep_seed_scope_visible(module):
    curves = {"101": np.ones((2, 16)), "102": np.full((2, 16), 3.0), "two_seed_mean": np.full((2, 16), 2.0)}
    missing = {"episodes": 0, "early_terminated_episodes": 0, "windows": 0,
               "samples": np.empty((0, 5)), "curve": None}
    scope1 = {"episodes": 1, "early_terminated_episodes": 0, "windows": 1,
              "samples": np.tile([[1.0, 4.0, 1.0, 5.0, 3.0]], (16, 1)), "curve": np.full((2, 16), 8.0)}
    scope2 = {"episodes": 2, "early_terminated_episodes": 1, "windows": 3,
              "samples": np.tile([[3.0, 2.0, 5.0, 7.0, 6.0]], (48, 1)), "curve": np.full((2, 16), 12.0)}
    groups = {("fixed_delay_8", "cadr_oracle_age"): {
        101: {"full": scope1, "early_termination_last32": missing},
        102: {"full": scope2, "early_termination_last32": scope2},
    }}
    step_rows, curve_rows = module.build_tables(groups, curves)
    pooled, = [row for row in step_rows if row["scope"] == "full" and row["training_seed"] == "pooled"]
    assert pooled["decision_steps"] == 64 and pooled["early_terminated_episodes"] == 1
    assert pooled["reconstruction_l2_mean"] == 2.5 and pooled["state_z_abs_max"] == 6.0
    assert pooled["executed_action_l2_mean"] == 4.0 and pooled["executed_action_l2_p95"] == 5.0
    full, tail = [row for row in curve_rows if row["horizon"] == 16 and row["training_seed"] == "pooled"]
    assert [full["windows"], full["contributing_seeds"], full["ensemble_state_mean_mse"]] == [4, 2, 10.0]
    assert [tail["contributing_seeds"], tail["e1_medium_v0_ensemble_state_mean_mse"]] == [1, 3.0]


def test_trace_binding_checks_pairing_and_frozen_normalization(module, tmp_path):
    config = {"eval_seed": 31000001}
    n = len(module.expected_episode_seeds(config))
    seed_ids = module.expected_episode_seeds(config)
    inputs = {
        "training_seed": np.array(101, dtype=np.int64), "scenario": np.array("fixed_delay_8"),
        "method": np.array("cadr_oracle_age"), "horizon": np.array(1000, dtype=np.int64),
        "episode_seeds": np.array(seed_ids, dtype=np.int64), "episode_lengths": np.full(n, 2, dtype=np.int64),
        "terminated": np.ones(n, dtype=bool), "truncated": np.zeros(n, dtype=bool),
        "returns": np.zeros(n, dtype=np.float64), "true_states": np.zeros((3 * n, 2), dtype=np.float32),
        "executed_actions": np.zeros((2 * n, 1), dtype=np.float32),
        "reconstructed_normalized_states": np.zeros((2 * n, 2), dtype=np.float32),
        "policy_action_deviation": np.zeros(2 * n, dtype=np.float64),
        "executed_action_deviation": np.zeros(2 * n, dtype=np.float64),
        "state_mean": np.zeros(2, dtype=np.float32), "state_std": np.ones(2, dtype=np.float32),
    }
    item = {
        "scenarios": ["fixed_delay_8"], "method_id": "cadr_oracle_age", "seed": 101,
        "run_id": "hopper_seed101_fixed_delay_8_cadr_oracle_age", "evaluation_key": "cadr_oracle_age",
        "evaluator_method": "cadr_oracle_age",
    }
    result = {
        "episode_seeds": seed_ids, "episode_lengths": [2] * n, "returns": [0.0] * n,
        "method": item["evaluator_method"], "scenario": "fixed_delay_8", "episodes": n,
        "privileged_selected_age": True,
    }
    summary = {"evaluations": {"fixed_delay_8": {"cadr_oracle_age": result}}}
    path = tmp_path / "trace.npz"
    np.savez(path, **inputs)
    episodes, horizon = module.load_trace(path, item, config, summary, inputs["state_mean"], inputs["state_std"], 1)
    assert len(episodes) == n and horizon == 1000 and all(len(episode.observations) == 3 for episode in episodes)
    np.savez(path, **(inputs | {"episode_seeds": inputs["episode_seeds"][::-1]}))
    with pytest.raises(ValueError, match="not paired"):
        module.load_trace(path, item, config, summary, inputs["state_mean"], inputs["state_std"], 1)
    np.savez(path, **(inputs | {"state_mean": np.ones(2, dtype=np.float32)}))
    with pytest.raises(ValueError, match="normalization"):
        module.load_trace(path, item, config, summary, inputs["state_mean"], inputs["state_std"], 1)

    clean_item = dict(item, scenarios=["clean_delay_0"], method_id="direct", evaluation_key="direct",
                      evaluator_method="direct_observation_iql")
    clean_result = dict(result, scenario="clean_delay_0", method="direct_observation_iql",
                        privileged_selected_age=False)
    clean_summary = {"evaluations": {"clean_delay_0": {"direct": clean_result}}}
    clean_trace = dict(inputs, scenario=np.array("clean_delay_0"), method=np.array("direct"))
    np.savez(path, **clean_trace)
    module.load_trace(path, clean_item, config, clean_summary, inputs["state_mean"], inputs["state_std"], 1)
    clean_trace["executed_action_deviation"][0] = 1e-9
    np.savez(path, **clean_trace)
    with pytest.raises(ValueError, match="nonzero clean direct action deviation"):
        module.load_trace(path, clean_item, config, clean_summary, inputs["state_mean"], inputs["state_std"], 1)


@pytest.mark.parametrize(("key", "bad", "flag"), [
    ("episode_seeds", [19, 17], "episode_seeds_equal"),
    ("episode_lengths", [1000, 41], "episode_lengths_equal"),
    ("returns", [-0.0, 345.0], "returns_bitwise_equal"),
])
def test_p2a_correspondence_requires_exact_seed_length_and_return_bits(module, key, bad, flag):
    archived = {"episodes": 2, "episode_seeds": [17, 19], "episode_lengths": [1000, 40], "returns": [0.0, 345.0]}
    reference = {"result": archived, "summary_sha256": "a" * 64,
                 "config_sha256": "b" * 64, "receipt_sha256": "c" * 64}
    good = module.verify_p2a_episode_match(dict(archived), reference, "case")
    assert good[flag] is True and good["episodes"] == 2
    assert good["p2a_summary_sha256"] == reference["summary_sha256"]
    with pytest.raises(ValueError, match=flag):
        module.verify_p2a_episode_match({**archived, key: bad}, reference, "case")


def test_published_e1_curve_is_bound_to_frozen_assets(module, tmp_path):
    source = ROOT / "results/revision/E1/dynamics"
    receipt_name, curve_name = "dynamics_receipt.json", "dynamics_horizon_mse.csv"
    inputs = {}
    for name in (receipt_name, curve_name):
        raw = (source / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(raw)
    receipt, receipt_hash = module.load_json(tmp_path / receipt_name)
    for seed in module.TRAINING_SEEDS:
        inputs[seed] = receipt["inputs"][str(seed)]
    pins = {
        "receipt": receipt_name, "receipt_sha256": receipt_hash, "csv": curve_name,
        "csv_sha256": receipt["outputs"][curve_name], "dataset_id": receipt["dataset_id"],
    }
    curves = module.load_e1_curve(tmp_path, pins, inputs)
    assert curves["two_seed_mean"].shape == (2, 16)
    path = tmp_path / curve_name
    path.write_bytes(path.read_bytes() + b"\n")
    assert sha256(path.read_bytes()).hexdigest() != pins["csv_sha256"]
    with pytest.raises(ValueError, match="published E1 curves"):
        module.load_e1_curve(tmp_path, pins, inputs)
