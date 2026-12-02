import json
import sys

import numpy as np
import pytest
import torch

from dt_corl_delay import delayed_eval, evaluate_checkpoints
from dt_corl_delay.channel import PolicyInput
from dt_corl_delay.oracle_age_eval import (
    CADR_ORACLE_AGE_OFFSET_METHOD,
    E1_AGE_OFFSET_SERIES,
    FirstArrivalOracleAgeOffsetCadrController,
    OracleAgeOffsetCadrController,
    configured_oracle_age_offset,
)


METHOD = CADR_ORACLE_AGE_OFFSET_METHOD


class Actor:
    device = torch.device("cpu")

    def act_normalized(self, state):
        return state


class Dynamics:
    state_dim = ensemble_size = 1

    def __init__(self, **_):
        pass

    def load_checkpoint(self, _):
        pass

    def eval(self):
        pass

    def rollout_age_candidates(self, observation, actions, maximum_age):
        assert maximum_age <= len(actions)
        return observation + torch.arange(maximum_age + 1).reshape(-1, 1, 1) / 8


class Episodes:
    _max_episode_steps = 6

    def __init__(self):
        self.actions = []

    def reset(self, *, seed):
        self.limit = 2 if seed == 10 else 6
        self.step_number = 0
        return np.array([0.125], dtype=np.float32), {}

    def step(self, action):
        self.step_number += 1
        self.actions.append(action.copy())
        # A real arrival is still a gate event when the payload equals the reset observation.
        return np.array([0.125], dtype=np.float32), float(action.item()), self.step_number == self.limit, False, {}

    def close(self):
        pass


class OneArrival:
    def reset(self):
        pass

    def sample(self, generated_step, _rng):
        return 2 if generated_step == 1 else 10


class RecordingFirstArrival(FirstArrivalOracleAgeOffsetCadrController):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.arrivals = []

    def set_oracle_packet_arrival(self, arrived):
        self.arrivals.append(arrived)
        super().set_oracle_packet_arrival(arrived)


def make_controller(controller_class, offset):
    return controller_class(agent=Actor(), dynamics=Dynamics(), state_mean=torch.zeros(1),
                            state_std=torch.ones(1), max_delay=8, ack_lag=1, oracle_age_offset=offset)


def evaluate(env, model, monkeypatch, delay=2):
    monkeypatch.setattr(delayed_eval, "_recover_environment", lambda *_: env)
    return delayed_eval.evaluate_controller(
        controller_factory=lambda: model, dataset_id="fixture", episodes=2, seed=10, ack_lag=1,
        cvar_alpha=0.2, method=METHOD, privileged_selected_age=True,
        scenario={"name": "fixture_delay", "type": "fixed", "delay": delay},
    )


def test_gate_uses_current_arrivals_through_episode_and_resets(monkeypatch):
    monkeypatch.setattr(delayed_eval, "build_delay_process", lambda _: OneArrival())
    model = make_controller(RecordingFirstArrival, -2)
    env = Episodes()
    result = evaluate(env, model, monkeypatch)
    assert model.arrivals == [False, False, False, False, False, True, False, False]
    # The long episode's decision 3 is already shifted. Decisions 4 and 5
    # stay shifted when only the ACK arrives or the channel delivers nothing.
    assert np.stack(env.actions).tobytes() == (
        np.array([[1], [2], [1], [2], [3], [1], [2], [3]], dtype=np.float32) / 8
    ).tobytes()
    assert result["age_offset_diagnostics"] == {
        "decision_steps": 8, "effective_offset_sum": -6, "fully_clipped_steps": 0,
        "mean_applied_offset": -2.0, "fully_clipped_fraction": 0.0,
        "offset_eligible_steps": 3, "offset_gated_off_steps": 5,
    }
    observation = np.array([0.125], dtype=np.float32)
    model.reset(observation)
    model.set_oracle_age(0)
    model.set_oracle_packet_arrival(False)
    model.act(PolicyInput(observation, ()), decision_step=0)
    assert model.age_offset_counts() == (0, 0, 0)
    assert model.offset_gated_off_steps == 1


def test_gated_steps_are_excluded_from_complete_clipping_denominator(monkeypatch):
    clipped = evaluate(Episodes(), make_controller(FirstArrivalOracleAgeOffsetCadrController, -2),
                       monkeypatch, delay=0)
    assert clipped["age_offset_diagnostics"] == {
        "decision_steps": 8, "effective_offset_sum": 0, "fully_clipped_steps": 6,
        "mean_applied_offset": 0.0, "fully_clipped_fraction": 1.0,
        "offset_eligible_steps": 6, "offset_gated_off_steps": 2,
    }
    absent = evaluate(Episodes(), make_controller(FirstArrivalOracleAgeOffsetCadrController, -2),
                      monkeypatch, delay=10)
    assert absent["age_offset_diagnostics"] == {
        "decision_steps": 8, "effective_offset_sum": 0, "fully_clipped_steps": 0,
        "mean_applied_offset": None, "fully_clipped_fraction": None,
        "offset_eligible_steps": 0, "offset_gated_off_steps": 8,
    }


def test_default_uses_preexisting_bitwise_actions_returns_and_schema(monkeypatch):
    monkeypatch.setattr(delayed_eval, "build_delay_process", lambda _: OneArrival())
    env = Episodes()
    previous_path = make_controller(OracleAgeOffsetCadrController, -2)
    result = evaluate(env, previous_path, monkeypatch)
    assert not hasattr(previous_path, "set_oracle_packet_arrival")
    assert np.stack(env.actions).tobytes() == (
        np.array([[1], [1], [1], [1], [1], [1], [2], [3]], dtype=np.float32) / 8
    ).tobytes()
    assert np.asarray(result["returns"], dtype="<f8").tobytes() == np.array([0.25, 1.125], dtype="<f8").tobytes()
    assert result["age_offset_diagnostics"] == {
        "decision_steps": 8, "effective_offset_sum": -10, "fully_clipped_steps": 2,
        "mean_applied_offset": -10 / 8, "fully_clipped_fraction": 2 / 8,
    }


@pytest.mark.parametrize("updates", [
    {"experiment_series": "ablation_v2_p2b1_hopper"},
    {"experiment_series": "ablation_v2_e1_hopper_wrong"},
    {"oracle_age_offset_start": "immediate"},
    {"include_cadr_oracle_age": True},
    {"evaluation_methods": ["direct", METHOD]},
])
def test_first_arrival_requires_the_dedicated_privileged_config(updates):
    config = {"experiment_series": E1_AGE_OFFSET_SERIES, "oracle_age_offset": -2,
              "oracle_age_offset_start": "first_arrival", "evaluation_methods": [METHOD]}
    assert configured_oracle_age_offset(config) == -2
    with pytest.raises(ValueError):
        configured_oracle_age_offset(config | updates)


def test_first_arrival_is_rejected_without_an_oracle_offset():
    with pytest.raises(ValueError, match="requires oracle_age_offset"):
        configured_oracle_age_offset({"oracle_age_offset_start": "first_arrival"})


@pytest.mark.parametrize("first_arrival", [False, True])
def test_checkpoint_cli_selects_only_the_requested_offset_path(monkeypatch, tmp_path, first_arrival):
    policy, dynamics = tmp_path / "p.pt", tmp_path / "d.pt"
    policy.write_bytes(b"policy fixture")
    dynamics.write_bytes(b"dynamics fixture")
    config = {
        "experiment_series": "ablation_v2_p2b1_hopper", "evaluation_methods": [METHOD], "oracle_age_offset": -2,
        "seed": 101, "eval_seed": 10, "eval_episodes": 2, "dataset_id": "fixture", "device": "cpu",
        "max_delay": 8, "ack_lag": 1, "cvar_alpha": 0.2, "posterior_memory_steps": 32,
        "posterior_decay_time": 16.0, "posterior_prior_strength": 1.0,
        "scenarios": [{"name": "fixed_2", "type": "fixed", "delay": 2}],
    }
    if first_arrival:
        config.update(experiment_series=E1_AGE_OFFSET_SERIES, oracle_age_offset_start="first_arrival")
    config_path, output = tmp_path / "config.json", tmp_path / "result"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(evaluate_checkpoints, "_load_agent", lambda *_: Actor())
    monkeypatch.setattr(evaluate_checkpoints, "DeltaDynamicsEnsemble", Dynamics)
    monkeypatch.setattr(delayed_eval, "_recover_environment", lambda *_: Episodes())
    checkpoints = {
        policy: {"dataset_metadata": {"dataset_id": "fixture"}, "config": {"algorithm": "iql"},
                 "state_mean": torch.zeros(1), "state_std": torch.ones(1)},
        dynamics: {"config": {"dynamics_hidden_dims": [], "dynamics_learning_rate": 0.01},
                   "dynamics": {"state_dim": 1, "action_dim": 1, "ensemble_size": 1}},
    }
    monkeypatch.setattr(evaluate_checkpoints.torch, "load", lambda path, **_: checkpoints[path])
    monkeypatch.setattr(sys, "argv", ["evaluate_checkpoints", "--config", str(config_path),
        "--base-checkpoint", str(policy), "--dynamics-checkpoint", str(dynamics), "--output", str(output)])
    evaluate_checkpoints.main()
    result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert result["evaluation_methods"] == [METHOD]
    assert set(result["evaluations"]["fixed_2"]) == {METHOD, "wall_seconds"}
    if first_arrival:
        assert result["oracle_age_offset_start"] == "first_arrival"
    else:
        assert "oracle_age_offset_start" not in result
    diagnostics = result["evaluations"]["fixed_2"][METHOD]["age_offset_diagnostics"]
    assert ("offset_eligible_steps" in diagnostics) is first_arrival
