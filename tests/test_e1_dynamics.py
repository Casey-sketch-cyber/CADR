from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/revision/evaluate_e1_dynamics.py"
SPEC = spec_from_file_location("evaluate_e1_dynamics", SCRIPT)
EVALUATOR = module_from_spec(SPEC)
SPEC.loader.exec_module(EVALUATOR)


def episode(length, initial=0):
    terminations = np.zeros(length, dtype=bool)
    terminations[-1] = True
    return SimpleNamespace(
        observations=np.arange(initial, initial + length + 1, dtype=np.float32)[:, None],
        actions=np.arange(initial, initial + length, dtype=np.float32)[:, None],
        terminations=terminations,
        truncations=np.zeros(length, dtype=bool),
    )


def test_clean_windows_use_episode_local_full_horizon_and_drop_tails():
    states, actions, stats = EVALUATOR.clean_windows([
        episode(33), episode(15, 100), episode(16, 200),
    ])

    assert states.shape == (3, 17, 1)
    assert actions.shape == (3, 16, 1)
    np.testing.assert_array_equal(states[:, 0, 0], [0, 16, 200])
    np.testing.assert_array_equal(states[:, -1, 0], [16, 32, 216])
    np.testing.assert_array_equal(actions[:, -1, 0], [15, 31, 215])
    assert stats == {
        "episodes": 3, "episodes_with_complete_windows": 2,
        "windows": 3, "discarded_tail_transitions": 16,
    }


def test_clean_windows_reject_an_unexpected_internal_boundary():
    trace = episode(17)
    trace.truncations[6] = True
    with pytest.raises(ValueError, match="internal episode boundary"):
        EVALUATOR.clean_windows([trace])


def test_scores_use_frozen_normalization_and_independent_open_loop_members():
    dynamics = SimpleNamespace(
        state_dim=1, action_dim=1, ensemble_size=2, device=torch.device("cpu"),
        members=[lambda sa: sa[:, 1:], lambda sa: sa[:, 1:] + 2 + sa[:, :1]],
    )
    observations = np.array([[[10], [14], [22]], [[10], [14], [22]]], dtype=np.float32)
    actions = np.array([[[2], [4]], [[2], [4]]], dtype=np.float32)
    result = EVALUATOR.score_windows(
        dynamics, observations, actions, torch.tensor([[10.0]]),
        torch.tensor([[2.0]]), batch_size=1,
    )

    # Normalized targets [2, 6], evolving member forecasts [2, 6] and [4, 14].
    np.testing.assert_array_equal(result, [[1.0, 16.0], [2.0, 32.0]])


def test_rollout_uses_deployment_state_clipping_at_every_step():
    dynamics = SimpleNamespace(
        state_dim=1, action_dim=1, ensemble_size=1, device=torch.device("cpu"),
        members=[lambda sa: sa[:, 1:]],
    )
    observations = np.array([[[0], [20], [-5]]], dtype=np.float32)
    actions = np.array([[[30], [-25]]], dtype=np.float32)
    result = EVALUATOR.score_windows(
        dynamics, observations, actions, torch.tensor([0.0]), torch.tensor([1.0]),
    )
    np.testing.assert_array_equal(result, np.zeros((2, 2)))
