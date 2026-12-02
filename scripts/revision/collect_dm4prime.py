"""Record an evaluation-only D-M4′ Hopper diagnostic with frozen checkpoints."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dt_corl_delay.delayed_eval import EvaluatedStep
from dt_corl_delay.evaluate_checkpoints import run
from dt_corl_delay.oracle_age_eval import CADR_ORACLE_AGE_METHOD
from dt_corl_delay.train_cadr import _load_agent


DATASET = "mujoco/hopper/medium-v0"
CONDITIONS = {
    "clean_delay_0": ("direct", "direct_observation_iql"),
    "fixed_delay_8": (CADR_ORACLE_AGE_METHOD, CADR_ORACLE_AGE_METHOD),
    "fixed_delay_16": (CADR_ORACLE_AGE_METHOD, CADR_ORACLE_AGE_METHOD),
}


class OracleDynamicsProbe:
    """Read the selected ensemble states without altering rollout output."""

    def __init__(self, dynamics: Any) -> None:
        self.dynamics = dynamics
        self.ensemble_size = dynamics.ensemble_size
        self.state_dim = dynamics.state_dim
        self.selected_members: torch.Tensor | None = None

    def rollout_age_candidates(self, *args, maximum_age: int, **kwargs) -> torch.Tensor:
        result = self.dynamics.rollout_age_candidates(*args, maximum_age=maximum_age, **kwargs)
        self.selected_members = result[maximum_age]
        return result


@dataclass
class Episode:
    seed: int
    states: list[np.ndarray]
    actions: list[np.ndarray] = field(default_factory=list)
    reconstructions: list[np.ndarray | None] = field(default_factory=list)
    terminated: bool = False
    truncated: bool = False


class TraceRecorder:
    def __init__(self) -> None:
        self.episodes: list[Episode] = []
        self.horizon: int | None = None
        self.probe: OracleDynamicsProbe | None = None

    def wrap_dynamics(self, dynamics: Any) -> OracleDynamicsProbe:
        self.probe = OracleDynamicsProbe(dynamics)
        return self.probe

    def record_step(self, step: EvaluatedStep) -> None:
        if self.horizon is None:
            self.horizon = step.horizon
        if self.horizon != step.horizon:
            raise ValueError("the D-M4′ environment horizon changed between episodes")
        if step.decision_step == 0:
            self.episodes.append(Episode(step.episode_seed, [step.observation]))
        episode = self.episodes[-1]
        if (
            episode.seed != step.episode_seed or len(episode.actions) != step.decision_step
            or episode.terminated or episode.truncated
            or not np.array_equal(episode.states[-1], step.observation)
        ):
            raise ValueError("nonconsecutive evaluator transitions in the D-M4′ trace")
        reconstructed = None
        if self.probe is not None and self.probe.selected_members is not None:
            reconstructed = self.probe.selected_members.mean(dim=0).cpu().numpy().copy()
            self.probe.selected_members = None
        # A missing rollout is the direct clean policy or the oracle's exact
        # age-zero bypass. Their reconstructed state is the true current state.
        episode.reconstructions.append(reconstructed)
        episode.actions.append(step.action)
        episode.states.append(step.next_observation)
        episode.terminated, episode.truncated = step.terminated, step.truncated


def frozen_condition(config: dict) -> tuple[str, str, str]:
    scenarios = config.get("scenarios", [])
    if len(scenarios) != 1 or scenarios[0]["name"] not in CONDITIONS:
        raise ValueError("D-M4′ requires exactly one reviewed Hopper condition")
    scene = scenarios[0]
    name = scene["name"]
    method, label = CONDITIONS[name]
    if (
        config.get("dataset_id") != DATASET or config.get("seed") not in (101, 102)
        or config.get("eval_seed") != 31_000_001 or config.get("eval_episodes") != 20
        or config.get("evaluation_methods") != [method] or config.get("required_methods") != [label]
        or config.get("include_cadr_oracle_age", False) is not (method == CADR_ORACLE_AGE_METHOD)
        or config.get("diagnostic_float64_dynamics", False) is not False
        or "oracle_age_offset" in config or scene.get("type") != "fixed"
        or scene.get("delay") != {"clean_delay_0": 0, "fixed_delay_8": 8, "fixed_delay_16": 16}[name]
    ):
        raise ValueError("D-M4′ config differs from the reviewed frozen Hopper diagnostic")
    return name, method, label


@torch.inference_mode()
def policy_deviation(
    agent, true_states: np.ndarray, reconstructions: list[np.ndarray | None],
    executed_actions: np.ndarray, state_mean: torch.Tensor, state_std: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    device = agent.device
    truth = (torch.as_tensor(true_states, dtype=torch.float32, device=device) - state_mean) / state_std
    reconstruction = truth.cpu().numpy().copy()
    for index, state in enumerate(reconstructions):
        if state is not None:
            reconstruction[index] = state
    reconstruction_tensor = torch.as_tensor(reconstruction, device=device)
    true_actions, reconstructed_actions = [], []
    # Compare after all environments have closed. A batch of one matches the
    # direct execution call and avoids reclassifying batched rounding as action
    # deviation. The exact age-zero bypass has the same normalized input.
    for index, recovered in enumerate(reconstructions):
        target_action = agent.act_normalized(truth[index:index + 1])
        estimate_action = (
            target_action if recovered is None else
            agent.act_normalized(reconstruction_tensor[index:index + 1])
        )
        true_actions.append(target_action)
        reconstructed_actions.append(estimate_action)
    true_actor = torch.cat(true_actions).double()
    reconstructed_actor = torch.cat(reconstructed_actions).double()
    executed = torch.as_tensor(executed_actions, device=device).double()
    policy_delta = torch.linalg.vector_norm(reconstructed_actor - true_actor, dim=-1)
    executed_delta = torch.linalg.vector_norm(executed - true_actor, dim=-1)
    return reconstruction, policy_delta.cpu().numpy(), executed_delta.cpu().numpy()


def trace_arrays(recorder: TraceRecorder, config: dict, scenario: str, method: str, result: dict,
                 agent, state_mean: torch.Tensor, state_std: torch.Tensor) -> dict:
    episodes = recorder.episodes
    seeds = [episode.seed for episode in episodes]
    lengths = [len(episode.actions) for episode in episodes]
    if (
        recorder.horizon is None or len(episodes) != config["eval_episodes"]
        or result["episode_seeds"] != seeds or result["episode_lengths"] != lengths
        or any(length < 1 or length > recorder.horizon for length in lengths)
    ):
        raise ValueError("the D-M4′ trace does not cover the evaluated episodes")
    truth = np.asarray([state for episode in episodes for state in episode.states], dtype=np.float32)
    actions = np.asarray([action for episode in episodes for action in episode.actions], dtype=np.float32)
    decisions = np.asarray([state for episode in episodes for state in episode.states[:-1]], dtype=np.float32)
    reconstruction, deviation, executed_deviation = policy_deviation(
        agent, decisions, [state for episode in episodes for state in episode.reconstructions],
        actions, state_mean, state_std,
    )
    returns = np.asarray(result["returns"], dtype=np.float64)
    if not all(np.isfinite(array).all() for array in (truth, actions, reconstruction, deviation, executed_deviation, returns)):
        raise ValueError("nonfinite D-M4′ trace values")
    return {
        "training_seed": np.asarray(config["seed"], dtype=np.int64),
        "scenario": np.asarray(scenario), "method": np.asarray(method),
        "horizon": np.asarray(recorder.horizon, dtype=np.int64),
        "episode_seeds": np.asarray(seeds, dtype=np.int64),
        "episode_lengths": np.asarray(lengths, dtype=np.int64),
        "terminated": np.asarray([e.terminated for e in episodes], dtype=bool),
        "truncated": np.asarray([e.truncated for e in episodes], dtype=bool),
        "returns": returns, "true_states": truth, "executed_actions": actions,
        "reconstructed_normalized_states": reconstruction, "policy_action_deviation": deviation,
        "executed_action_deviation": executed_deviation,
        "state_mean": state_mean.reshape(-1).cpu().numpy(), "state_std": state_std.reshape(-1).cpu().numpy(),
    }


def collect(config_path: Path, base_checkpoint: Path, dynamics_checkpoint: Path, output: Path) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scenario, method, label = frozen_condition(config)
    recorder = TraceRecorder()
    summary = run(config_path, base_checkpoint, dynamics_checkpoint, output,
                  step_observer=recorder.record_step,
                  dynamics_probe=recorder.wrap_dynamics if method == CADR_ORACLE_AGE_METHOD else None)
    result = summary["evaluations"][scenario][method]
    if result["method"] != label or result["privileged_selected_age"] is not (method == CADR_ORACLE_AGE_METHOD):
        raise ValueError("unexpected D-M4′ evaluator method or information boundary")

    device = torch.device(config.get("device", "cuda"))
    checkpoint = torch.load(base_checkpoint, map_location=device, weights_only=False)
    agent_kind = checkpoint.get("agent_kind", checkpoint["config"].get("algorithm", "iql"))
    if agent_kind != "iql":
        raise ValueError("D-M4′ action deviation requires the frozen IQL actor")
    arrays = trace_arrays(recorder, config, scenario, method, result, _load_agent(checkpoint, device),
                          checkpoint["state_mean"].to(device), checkpoint["state_std"].to(device))
    target = output / "trace.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "base-checkpoint", "dynamics-checkpoint", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    print(collect(args.config.resolve(), args.base_checkpoint.resolve(),
                  args.dynamics_checkpoint.resolve(), args.output.resolve()))


if __name__ == "__main__":
    main()
