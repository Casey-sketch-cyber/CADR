"""CPU fixtures for ManiSkill DP age-offset calibration and legacy equivalence."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dt_corl_delay import delayed_eval, evaluate_maniskill_cadr_diffusion as evaluator
from dt_corl_delay.maniskill_diffusion import (
    CadrDiffusionPolicyController,
    FirstArrivalOracleAgeOffsetDiffusionPolicyController,
    OfficialDiffusionPolicyController,
)
from dt_corl_delay.oracle_age_eval import (
    CADR_ORACLE_AGE_OFFSET_METHOD,
    STACKCUBE_E6_AGE_OFFSET_SERIES,
    configured_diffusion_oracle_age_offset,
    configured_oracle_age_offset,
)


HORIZON = 24
ORACLE = "cadr_oracle_age"
OFFSET = CADR_ORACLE_AGE_OFFSET_METHOD
ROOT = Path(__file__).resolve().parents[1]

# Captured from 614e6a7 before introducing the diffusion offset path. The
# digest covers binary actions, two-frame histories, ages, DP inputs, aggregate
# diagnostics, returns, and success steps, with wall-clock timing excluded.
LEGACY_SNAPSHOTS = {
    "direct": "d25360c8f114b1bf49eb67b66cdd126326ff71f4ae02e43097cc05f6e78ec56d",
    "full_hazard": "4b18e91bffb40d0b17637286e4beecd776ee342726be4bb9db70240759c87b50",
    "in_order_age": "1a56cb2e3101fe99aa7c32927d2eafc44fc78e6dcf72962bafbb327d4d4a3f76",
    "upper_quantile": "00bc3420f82dc7fe89c2b25b4f684dd2d63fa2492e64cb3ff2c17315f6bef255",
    ORACLE: "8c829220255bc7050d2b93f2b93c77c0bf9993750324020954b5a21781748956",
}


class Agent:
    def __init__(self):
        self.calls = []

    def get_action(self, observations):
        self.calls.append(observations.clone().numpy())
        base = observations[:, :1, :1] / 8 + observations[:, -1:, :1] / 4
        return base + torch.arange(8, dtype=torch.float32).reshape(1, 8, 1) / 128


class Dynamics:
    state_dim = action_dim = 1
    ensemble_size = 2

    def rollout_age_candidates(self, observation, actions, maximum_age):
        assert 0 <= maximum_age <= len(actions)
        ages = torch.arange(maximum_age + 1, dtype=torch.float32).reshape(-1, 1, 1)
        return observation + ages * torch.tensor([1, 2], dtype=torch.float32).reshape(1, 2, 1) / 16


class Environment:
    _max_episode_steps = HORIZON

    def reset(self, *, seed):
        self.position = 0
        self.origin = 1 + seed % 4
        return self.observation(), {}

    def observation(self):
        return np.array([(self.origin + self.position) / 64], dtype=np.float32)

    def step(self, action):
        self.position += 1
        reward = float(action.item())
        return self.observation(), reward, False, False, {"success": reward > 1 / 8}

    def close(self):
        pass


def bytes_hex(values, dtype):
    return np.asarray(values, dtype=dtype).tobytes().hex()


def trace_controller(monkeypatch, controller, delay, method, privileged):
    trace = {"actions": [], "histories": [], "ages": [], "lengths_before": [], "raw": []}
    act = controller.act

    def observe_action(policy_input, decision_step):
        history = controller._actions
        trace["lengths_before"].append(history if isinstance(history, int) else len(history))
        trace["raw"].append(policy_input.observation.copy())
        action = act(policy_input, decision_step)
        history = controller._state_history if hasattr(controller, "_state_history") else controller._observations
        trace["histories"].append(np.stack(tuple(history)))
        if hasattr(controller, "_diagnostics"):
            trace["ages"].append(controller._diagnostics["selected_age"][-1])
        trace["actions"].append(action.copy())
        return action

    monkeypatch.setattr(controller, "act", observe_action)
    monkeypatch.setattr(delayed_eval, "_recover_environment", lambda *_: Environment())
    result = delayed_eval.evaluate_controller(
        controller_factory=lambda: controller,
        dataset_id="fixture", scenario={"name": f"fixed_delay_{delay}", "type": "fixed", "delay": delay},
        episodes=1, seed=12, ack_lag=1, cvar_alpha=0.2, method=method,
        privileged_selected_age=privileged, record_success_steps=True,
    )
    return trace, result


def make_controller(method, *, offset=0):
    common = {"agent": Agent(), "device": torch.device("cpu"), "obs_horizon": 2, "act_horizon": 8}
    if method == "direct":
        return OfficialDiffusionPolicyController(**common)
    arguments = {
        **common, "dynamics": Dynamics(), "state_mean": torch.zeros((1, 1)),
        "state_std": torch.ones((1, 1)), "max_delay": 8, "ack_lag": 1,
    }
    if method == "full_hazard":
        arguments["age_posterior"] = "hazard"
    elif method == "in_order_age":
        arguments["age_decision_rule"] = "in_order_age"
    elif method == "upper_quantile":
        arguments.update(age_decision_rule="upper_quantile", age_quantile=0.90,
                         age_posterior="hazard", decay_time=12.0)
    elif method == ORACLE:
        arguments["age_source"] = ORACLE
    elif method == OFFSET:
        return FirstArrivalOracleAgeOffsetDiffusionPolicyController(**arguments, oracle_age_offset=offset)
    return CadrDiffusionPolicyController(**arguments)


def legacy_digest(monkeypatch, method):
    controller = make_controller(method)
    trace, result = trace_controller(monkeypatch, controller, 4, method, method == ORACLE)
    snapshot = {
        "action_bits": bytes_hex(trace["actions"], "<f4"),
        "history_bits": bytes_hex(trace["histories"], "<f4"),
        "selected_age_bits": bytes_hex(trace["ages"], "<f8"),
        "replan_input_bits": bytes_hex(controller.agent.calls, "<f4"),
        "diagnostics": {key: bytes_hex(value, "<f8") for key, value in controller.diagnostics().items()},
        "return_bits": bytes_hex(result["returns"], "<f8"),
        "episode_success_steps": result["episode_success_steps"],
    }
    return sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize(("method", "digest"), LEGACY_SNAPSHOTS.items())
def test_default_dp_matches_preoffset_bitwise_snapshots(monkeypatch, method, digest):
    assert legacy_digest(monkeypatch, method) == digest


@pytest.mark.parametrize("delay", [2, 4])
def test_zero_offset_matches_oracle_by_bits(monkeypatch, delay):
    old, new = make_controller(ORACLE), make_controller(OFFSET)
    old_trace, old_result = trace_controller(monkeypatch, old, delay, ORACLE, True)
    new_trace, new_result = trace_controller(monkeypatch, new, delay, OFFSET, True)
    for key in ("actions", "histories"):
        assert bytes_hex(new_trace[key], "<f4") == bytes_hex(old_trace[key], "<f4")
    assert bytes_hex(new_trace["ages"], "<f8") == bytes_hex(old_trace["ages"], "<f8")
    assert bytes_hex(new.agent.calls, "<f4") == bytes_hex(old.agent.calls, "<f4")
    assert bytes_hex(new_result["returns"], "<f8") == bytes_hex(old_result["returns"], "<f8")
    assert new_result["episode_success_steps"] == old_result["episode_success_steps"]
    assert new.diagnostics() == old.diagnostics()
    assert new_result["age_offset_diagnostics"]["effective_offset_sum"] == 0
    assert new_result["age_offset_diagnostics"]["fully_clipped_steps"] == 0


@pytest.mark.parametrize("delay", [2, 4])
@pytest.mark.parametrize("offset", [-1, 1])
def test_first_arrival_and_every_step_update_both_replan_frames(monkeypatch, delay, offset):
    model = make_controller(OFFSET, offset=offset)
    trace, result = trace_controller(monkeypatch, model, delay, OFFSET, True)
    # Reset is not a packet arrival. The first generated packet is sent after
    # decision 0, at generation step 1, so delivery is at decision delay + 1.
    gated = delay + 1
    eligible = HORIZON - gated
    expected_ages = [min(step, delay) for step in range(gated)] + [delay + offset] * eligible
    assert trace["ages"] == expected_ages
    assert result["episode_lengths"] == [HORIZON]
    assert result["age_offset_diagnostics"] == {
        "decision_steps": HORIZON, "offset_eligible_steps": eligible, "offset_gated_off_steps": gated,
        "effective_offset_sum": eligible * offset, "fully_clipped_steps": 0,
        "mean_applied_offset": float(offset), "fully_clipped_fraction": 0.0,
    }
    # The fake ensemble's mean advances 3/32 per selected age step.
    reconstructed = np.stack(trace["raw"]) + np.asarray(expected_ages, dtype=np.float32)[:, None] * (3 / 32)
    assert np.array_equal(np.stack(trace["histories"])[:, -1], reconstructed)
    for replan in (8, 16):
        assert np.array_equal(model.agent.calls[replan // 8][0], reconstructed[replan - 1:replan + 1])
    assert model._replans == 3
    assert model.diagnostics()["mean_executed_chunk_length"] == 8.0
    assert trace["lengths_before"] == list(range(HORIZON)) and len(model._actions) == HORIZON


def test_fixed_delay_eight_is_completely_clipped_after_first_arrival(monkeypatch):
    model = make_controller(OFFSET, offset=1)
    trace, result = trace_controller(monkeypatch, model, 8, OFFSET, True)
    assert trace["ages"] == [min(step, 8) for step in range(HORIZON)]
    diagnostics = result["age_offset_diagnostics"]
    assert diagnostics["offset_gated_off_steps"] == 9
    assert diagnostics["fully_clipped_steps"] == diagnostics["offset_eligible_steps"] == HORIZON - 9
    assert diagnostics["mean_applied_offset"] == 0.0 and diagnostics["fully_clipped_fraction"] == 1.0


def offset_options():
    return {
        "experiment_series": STACKCUBE_E6_AGE_OFFSET_SERIES, "oracle_age_offset": -1,
        "oracle_age_offset_start": "first_arrival", "evaluation_methods": [OFFSET], "required_methods": [OFFSET],
        "include_cadr_oracle_age": False, "include_oracle_upper_bound": False,
    }


@pytest.mark.parametrize("updates", [
    {"experiment_series": "ablation_v2_e6_calibration_hopper"},
    {"experiment_series": "ablation_v2_p2b1_hopper", "oracle_age_offset_start": "immediate"},
    {"experiment_series": "formal_v1_maniskill_synthetic"},
    {"include_cadr_oracle_age": True},
    {"include_oracle_upper_bound": True},
    {"age_decision_rule": "upper_quantile", "age_quantile": 0.90},
    {"oracle_age_offset_start": "immediate"},
    {"oracle_age_offset": 2},
    {"oracle_age_offset": True},
    {"evaluation_methods": [OFFSET, ORACLE]},
])
def test_diffusion_config_rejects_incompatible_offset_options(updates):
    with pytest.raises(ValueError):
        configured_diffusion_oracle_age_offset(offset_options() | updates)


def v1_config():
    path = ROOT / "configs/generated_formal_v1_stackcube_synthetic_seed101.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_offset_requires_explicit_gate_and_is_absent_from_v1_stackcube():
    options = offset_options()
    assert configured_oracle_age_offset(options) == configured_diffusion_oracle_age_offset(options) == -1
    del options["oracle_age_offset_start"]
    with pytest.raises(ValueError):
        configured_diffusion_oracle_age_offset(options)
    assert configured_oracle_age_offset(v1_config()) is None
    assert configured_diffusion_oracle_age_offset(v1_config()) is None


def test_dp_evaluator_wires_only_privileged_offset_and_records_diagnostics(monkeypatch, tmp_path):
    policy, dynamics, replay = (tmp_path / name for name in ("p.pt", "d.pt", "demo.h5"))
    for path in (policy, dynamics, replay):
        path.write_bytes(b"synthetic fixture")
    config = v1_config() | offset_options() | {
        "device": "cpu", "dataset_path": str(replay), "eval_episodes": 1, "eval_seed": 12,
        "scenarios": [{"name": "fixed_delay_2", "type": "fixed", "delay": 2}], "record_success_steps": True,
        "environment": {"max_episode_steps": HORIZON},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    model = Dynamics()
    monkeypatch.setattr(model, "load_checkpoint", lambda _: None, raising=False)
    monkeypatch.setattr(model, "eval", lambda: None, raising=False)
    monkeypatch.setattr(evaluator, "official_maniskill_source_provenance", lambda _: {})
    monkeypatch.setattr(evaluator, "load_official_diffusion_agent", lambda **_: (Agent(), {}))
    monkeypatch.setattr(evaluator, "load_offline_transitions", lambda *_: SimpleNamespace(
        metadata={"state_dim": 1, "action_dim": 1}, state_mean=torch.zeros(1), state_std=torch.ones(1),
    ))
    monkeypatch.setattr(evaluator, "DeltaDynamicsEnsemble", lambda **_: model)
    monkeypatch.setattr(evaluator.torch, "load", lambda *_, **__: {"config": config, "dynamics": {}, "step": 20000})
    monkeypatch.setattr(delayed_eval, "_recover_environment", lambda *_: Environment())
    result = evaluator.run(path, policy, dynamics, tmp_path, tmp_path / "out")

    assert result["evaluation_methods"] == [OFFSET]
    assert result["oracle_age_offset"] == -1 and result["oracle_age_offset_start"] == "first_arrival"
    assert result["included_privileged_cadr_oracle_age_offset"] is True
    assert result["information_boundary"] == "privileged_selected_age_evaluation_only"
    rows = result["evaluations"]["fixed_delay_2"]
    assert list(rows) == [OFFSET]
    assert rows[OFFSET]["method"] == OFFSET and rows[OFFSET]["privileged_selected_age"] is True
    assert rows[OFFSET]["age_offset_diagnostics"]["offset_eligible_steps"] == HORIZON - 3
    assert len(rows[OFFSET]["episode_success_steps"][0]) == HORIZON
