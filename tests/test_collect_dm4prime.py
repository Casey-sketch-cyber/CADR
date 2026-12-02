import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

from dt_corl_delay import delayed_eval, evaluate_checkpoints
from dt_corl_delay.controllers import DirectObservationController
from dt_corl_delay.oracle_age_eval import CADR_ORACLE_AGE_METHOD, OracleAgeCadrController


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/revision"))
    return importlib.import_module("collect_dm4prime")


class Actor:
    device = torch.device("cpu")

    def act_normalized(self, states):
        return states.square() / 4

    def act(self, states, mean, std):
        states = torch.as_tensor(states).unsqueeze(0)
        return self.act_normalized((states - mean) / std).squeeze(0).numpy()


class BatchSensitiveActor(Actor):
    def act_normalized(self, states):
        action = super().act_normalized(states)
        return action if len(states) == 1 else action + 1e-4


class Dynamics:
    ensemble_size = 2
    state_dim = 1

    def rollout_age_candidates(self, state, actions, maximum_age):
        assert maximum_age <= len(actions)
        ages = torch.arange(maximum_age + 1, dtype=torch.float32)[:, None, None]
        return state + ages * torch.tensor([0.125, 0.375])[None, :, None]


class MutableEpisode:
    _max_episode_steps = 8

    def __init__(self):
        self.actions = []

    def reset(self, *, seed):
        self.steps = 0
        self.state = np.array([0.125], dtype=np.float32)
        return self.state, {}

    def step(self, action):
        self.actions.append(action.copy())
        self.state += 0.125
        self.steps += 1
        return self.state, action.item(), self.steps == 4, False, {}

    def close(self):
        pass


def evaluate(monkeypatch, env, factory, method, delay, step_observer=None):
    monkeypatch.setattr(delayed_eval, "_recover_environment", lambda *_: env)
    return delayed_eval.evaluate_controller(
        controller_factory=factory,
        dataset_id="fixture", scenario={"name": f"fixed_delay_{delay}", "type": "fixed", "delay": delay},
        episodes=1, seed=1001, ack_lag=1, cvar_alpha=0.2, method=method,
        privileged_selected_age=method == CADR_ORACLE_AGE_METHOD, step_observer=step_observer,
    )


def test_oracle_trace_matches_uninstrumented_actions_and_observation_clock(module, monkeypatch):
    normal, instrumented = MutableEpisode(), MutableEpisode()
    actor, mean, std = Actor(), torch.zeros(1), torch.ones(1)
    recorder = module.TraceRecorder()

    def oracle(dynamics):
        return OracleAgeCadrController(agent=actor, dynamics=dynamics, state_mean=mean,
                                       state_std=std, max_delay=4, ack_lag=1)

    baseline = evaluate(monkeypatch, normal, lambda: oracle(Dynamics()), CADR_ORACLE_AGE_METHOD, 2)
    wrapped = recorder.wrap_dynamics(Dynamics())
    measured = evaluate(monkeypatch, instrumented, lambda: oracle(wrapped), CADR_ORACLE_AGE_METHOD, 2,
                        recorder.record_step)
    assert np.stack(normal.actions).tobytes() == np.stack(instrumented.actions).tobytes()
    assert measured.keys() == baseline.keys()
    assert np.asarray(measured["returns"], dtype="<f8").tobytes() == np.asarray(
        baseline["returns"], dtype="<f8",
    ).tobytes()
    raw = module.trace_arrays(recorder, {"seed": 101, "eval_episodes": 1}, "fixed_delay_2",
                              CADR_ORACLE_AGE_METHOD, measured, actor, mean, std)
    assert raw["horizon"] == 8
    assert raw["episode_seeds"].tolist() == [1001]
    assert raw["episode_lengths"].tolist() == [4]
    assert raw["terminated"].tolist() == [True]
    assert raw["truncated"].tolist() == [False]
    assert raw["true_states"].ravel().tolist() == [0.125, 0.25, 0.375, 0.5, 0.625]
    assert raw["reconstructed_normalized_states"].ravel().tolist() == [0.125, 0.375, 0.625, 0.75]
    np.testing.assert_array_equal(raw["executed_actions"], instrumented.actions)
    truth = raw["true_states"][:-1, 0]
    reconstruction = raw["reconstructed_normalized_states"][:, 0]
    np.testing.assert_array_equal(raw["policy_action_deviation"], np.abs(reconstruction**2 - truth**2) / 4)
    action = raw["executed_actions"][:, 0]
    expected_executed_deviation = np.abs(action.astype(np.float64) - (truth**2 / 4).astype(np.float64))
    np.testing.assert_array_equal(raw["executed_action_deviation"], expected_executed_deviation)
    assert raw["executed_action_deviation"].dtype == np.float64
    assert np.any(raw["executed_action_deviation"] != raw["policy_action_deviation"])


def test_clean_direct_records_exact_state_and_zero_actor_deviation(module, monkeypatch):
    actor, mean, std = BatchSensitiveActor(), torch.tensor([0.125]), torch.tensor([0.5])
    env, recorder = MutableEpisode(), module.TraceRecorder()
    result = evaluate(monkeypatch, env, lambda: DirectObservationController(actor, mean, std),
                      "direct_observation_iql", 0, recorder.record_step)
    raw = module.trace_arrays(recorder, {"seed": 102, "eval_episodes": 1}, "clean_delay_0", "direct",
                              result, actor, mean, std)
    assert raw["reconstructed_normalized_states"].ravel().tolist() == [0.0, 0.25, 0.5, 0.75]
    assert raw["policy_action_deviation"].tolist() == [0.0] * 4
    assert raw["executed_action_deviation"].tobytes() == np.zeros(4, dtype=np.float64).tobytes()


def test_instrumented_checkpoint_entrypoint_rejects_resume(tmp_path):
    with pytest.raises(ValueError, match="requires a fresh run"):
        evaluate_checkpoints.run(tmp_path / "config.json", tmp_path / "base.pt", tmp_path / "dyn.pt",
                                 tmp_path / "old", resume=True, step_observer=lambda _: None)


def test_frozen_diagnostic_declines_held_out_seed(module):
    config = {"dataset_id": module.DATASET, "seed": 101, "eval_seed": 31_000_001, "eval_episodes": 20,
              "evaluation_methods": [CADR_ORACLE_AGE_METHOD], "required_methods": [CADR_ORACLE_AGE_METHOD],
              "include_cadr_oracle_age": True,
              "scenarios": [{"name": "fixed_delay_8", "type": "fixed", "delay": 8}]}
    assert module.frozen_condition(config) == ("fixed_delay_8", CADR_ORACLE_AGE_METHOD, CADR_ORACLE_AGE_METHOD)
    with pytest.raises(ValueError, match="reviewed frozen Hopper diagnostic"):
        module.frozen_condition(config | {"seed": 103})
