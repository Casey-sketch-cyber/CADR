"""Evaluate frozen Hopper dynamics on fixed, clean open-loop trajectory windows."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from typing import Any, Iterable

import numpy as np
import torch

from dt_corl_delay.dynamics import DeltaDynamicsEnsemble
from dt_corl_delay.provenance import (
    file_sha256, package_source_provenance, verify_package_source_unchanged,
)


DATASET = "mujoco/hopper/medium-v0"
HORIZON = 16
TRAINING_SEEDS = (101, 102)
STATE_CLIP = 20.0
P2A_PLAN = Path("results/revision/T6/p2a_plan.json")
P2A_PLAN_SHA256 = "2b990129936cff5a052bbbb7d8ed52f8ff9285ed9609c9a7d27440a832d355b2"


def clean_windows(
    episodes: Iterable[Any], horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Take episode-local windows at starts 0, horizon, 2*horizon, and so on."""
    if horizon < 1:
        raise ValueError("window horizon must be positive")
    state_chunks, action_chunks = [], []
    episode_count = eligible = discarded = 0
    for episode in episodes:
        episode_count += 1
        states = np.asarray(episode.observations, dtype=np.float32)
        actions = np.asarray(episode.actions, dtype=np.float32)
        if states.ndim != 2 or actions.ndim != 2 or len(states) != len(actions) + 1:
            raise ValueError(f"episode {episode_count}: expected T+1 states and T actions")
        terminations = np.asarray(episode.terminations, dtype=bool)
        truncations = np.asarray(episode.truncations, dtype=bool)
        if terminations.shape != (len(actions),) or truncations.shape != (len(actions),):
            raise ValueError(f"episode {episode_count}: invalid boundary flags")
        if np.any(terminations[:-1] | truncations[:-1]):
            raise ValueError(f"episode {episode_count}: unexpected internal episode boundary")
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError(f"episode {episode_count}: non-finite states or actions")
        count, remainder = divmod(len(actions), horizon)
        discarded += remainder
        if count == 0:
            continue
        starts = horizon * np.arange(count)[:, None]
        state_chunks.append(states[starts + np.arange(horizon + 1)])
        action_chunks.append(actions[:count * horizon].reshape(count, horizon, actions.shape[1]))
        eligible += 1
    if not action_chunks:
        raise ValueError("the clean dataset has no complete prediction windows")
    states = np.concatenate(state_chunks)
    actions = np.concatenate(action_chunks)
    return states, actions, {
        "episodes": episode_count,
        "episodes_with_complete_windows": eligible,
        "windows": len(actions),
        "discarded_tail_transitions": discarded,
    }


@torch.inference_mode()
def score_windows(
    dynamics: DeltaDynamicsEnsemble,
    observations: np.ndarray,
    actions: np.ndarray,
    state_mean: torch.Tensor,
    state_std: torch.Tensor,
    batch_size: int = 4096,
) -> np.ndarray:
    """Return [ensemble state-mean MSE, mean member MSE] for each horizon."""
    if len(actions) == 0 or batch_size < 1:
        raise ValueError("need at least one window and a positive batch size")
    if observations.shape != (len(actions), actions.shape[1] + 1, dynamics.state_dim):
        raise ValueError("window observations do not match the dynamics state shape")
    if actions.shape[-1] != dynamics.action_dim:
        raise ValueError("window actions do not match the dynamics action shape")
    if state_mean.numel() != dynamics.state_dim or state_std.numel() != dynamics.state_dim:
        raise ValueError("archived state normalization does not match the dynamics state shape")
    if state_mean.dtype != torch.float32 or state_std.dtype != torch.float32:
        raise ValueError("archived state normalization must use float32")
    if not torch.isfinite(state_mean).all() or not torch.isfinite(state_std).all() or (state_std <= 0).any():
        raise ValueError("archived state normalization must be finite with positive scales")
    device = dynamics.device
    state_mean = state_mean.reshape(-1).to(device)
    state_std = state_std.reshape(-1).to(device)
    horizon = actions.shape[1]
    sums = torch.zeros((2, horizon), dtype=torch.float64, device=device)
    for start in range(0, len(actions), batch_size):
        stop = start + batch_size
        reference = torch.as_tensor(observations[start:stop], device=device)
        reference = (reference - state_mean) / state_std
        recorded_actions = torch.as_tensor(actions[start:stop], device=device)
        member_states = reference[:, 0, :].expand(dynamics.ensemble_size, -1, -1)
        for step in range(horizon):
            action = recorded_actions[:, step, :]
            member_states = torch.stack([
                (state + member(torch.cat((state, action), dim=-1))).clamp(-STATE_CLIP, STATE_CLIP)
                for state, member in zip(member_states, dynamics.members, strict=True)
            ])
            target = reference[:, step + 1, :].double()
            mean_error = member_states.mean(dim=0).double() - target
            member_errors = member_states.double() - target
            sums[0, step] += mean_error.square().sum()
            sums[1, step] += member_errors.square().sum() / dynamics.ensemble_size
    if not torch.isfinite(sums).all():
        raise ValueError("non-finite rollout error")
    return (sums / (len(actions) * dynamics.state_dim)).cpu().numpy()


def verify_inputs(project_root: Path) -> dict[int, dict[str, dict[str, Any]]]:
    # Git checkout can convert canonical LF to CRLF on Windows.
    content = (project_root / P2A_PLAN).read_bytes().replace(b"\r\n", b"\n")
    if sha256(content).hexdigest() != P2A_PLAN_SHA256:
        raise ValueError("published P2a plan SHA-256 differs")
    batches = json.loads(content)["batches"]
    inputs = {
        batch["training_seed"]: {row["role"]: row for row in batch["inputs"]}
        for batch in batches
        if batch["task"] == "hopper" and batch["training_seed"] in TRAINING_SEEDS
    }
    if set(inputs) != set(TRAINING_SEEDS):
        raise ValueError("the archived batches must include both Hopper seeds")
    files = {row["path"]: row for by_role in inputs.values() for row in by_role.values()}
    for relative_path, record in files.items():
        path = project_root / relative_path
        if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ValueError(f"archived input size or SHA-256 differs: {relative_path}")
    return inputs


def write_curve(output: Path, curves: dict[int, np.ndarray], mean: np.ndarray) -> None:
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.figure import Figure

    figure = Figure(figsize=(5.7, 3.6), layout="constrained")
    FigureCanvasPdf(figure)
    axes = figure.subplots()
    steps = np.arange(1, HORIZON + 1)
    for seed, curve in curves.items():
        axes.plot(steps, curve[0], linewidth=1, alpha=0.45, label=f"State mean, seed {seed}")
    axes.plot(steps, mean[0], color="#194677", marker="o", markersize=3, label="State mean, two-seed average")
    axes.plot(steps, mean[1], color="#A04018", linestyle="--", label="Member MSE, two-seed average")
    axes.set(xlabel="Prediction horizon (steps)", ylabel="Normalized state MSE", xlim=(1, HORIZON), ylim=(0, None))
    axes.set_xticks([1, 4, 8, 12, 16])
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False, fontsize=8)
    figure.savefig(output, metadata={"CreationDate": None, "ModDate": None})


def run(project_root: Path, output: Path, device: torch.device) -> None:
    if output.exists():
        raise FileExistsError(output)
    package_versions = {name: version(name) for name in ("torch", "numpy", "minari", "matplotlib")}
    inputs = verify_inputs(project_root)
    source = package_source_provenance()
    script_sha256 = file_sha256(Path(__file__))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    os.environ["MINARI_DATASETS_PATH"] = str(project_root / "datasets/minari")
    import minari

    dataset = minari.load_dataset(DATASET, download=False)
    observations, actions, scope = clean_windows(dataset.iterate_episodes())
    curves = {}
    model_details = {}
    for seed in TRAINING_SEEDS:
        policy_path = project_root / inputs[seed]["policy"]["path"]
        dynamics_path = project_root / inputs[seed]["dynamics"]["path"]
        policy = torch.load(policy_path, map_location="cpu", weights_only=False)
        checkpoint = torch.load(dynamics_path, map_location="cpu", weights_only=False)
        config, state = checkpoint["config"], checkpoint["dynamics"]
        if config["seed"] != seed or config["dataset_id"] != DATASET or policy["dataset_metadata"]["dataset_id"] != DATASET:
            raise ValueError(f"Hopper checkpoint metadata mismatch for training seed {seed}")
        dynamics = DeltaDynamicsEnsemble(
            state_dim=int(state["state_dim"]), action_dim=int(state["action_dim"]),
            hidden_dims=tuple(config["dynamics_hidden_dims"]),
            ensemble_size=int(state["ensemble_size"]),
            learning_rate=float(config["dynamics_learning_rate"]), device=device,
        )
        dynamics.load_checkpoint(state)
        dynamics.eval()
        curves[seed] = score_windows(dynamics, observations, actions, policy["state_mean"], policy["state_std"])
        model_details[str(seed)] = {"checkpoint_step": int(checkpoint["step"]), "ensemble_size": dynamics.ensemble_size}

    verify_package_source_unchanged(source)
    if file_sha256(Path(__file__)) != script_sha256:
        raise RuntimeError("E1 dynamics evaluator changed during the run")
    overall = np.mean(list(curves.values()), axis=0)
    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / "dynamics_horizon_mse.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["training_seed", "horizon", "windows", "ensemble_state_mean_mse", "mean_member_mse"])
        for seed, curve in (*curves.items(), ("two_seed_mean", overall)):
            for step, (state_mse, member_mse) in enumerate(curve.T, start=1):
                writer.writerow([seed, step, scope["windows"], state_mse, member_mse])
    plot_path = output / "dynamics_horizon_mse.pdf"
    write_curve(plot_path, curves, overall)
    receipt = {
        "schema_version": 1,
        "dataset_id": DATASET,
        "data_scope": "clean benchmark trajectories, including possible training overlap",
        "window_selection": "within every episode, use starts 0,16,32,... with sixteen recorded actions; discard shorter tails",
        "normalization": "deployment state_mean and state_std from the archived IQL checkpoint for each seed",
        "state_clip_after_every_step": STATE_CLIP,
        "maximum_horizon": HORIZON,
        "weighting": "equal components and windows within each seed, then equal seed means",
        "training_seeds": list(TRAINING_SEEDS),
        "scope": scope,
        "models": model_details,
        "p2a_plan_sha256": P2A_PLAN_SHA256,
        "inputs": inputs,
        "evaluator_sha256": script_sha256,
        "package_source_tree_sha256": source["tree_sha256"],
        "runtime": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "packages": package_versions,
        },
        "outputs": {path.name: file_sha256(path) for path in (csv_path, plot_path)},
    }
    with (output / "dynamics_receipt.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    run(args.project_root.resolve(), args.output.resolve(), torch.device(args.device))


if __name__ == "__main__":
    main()
