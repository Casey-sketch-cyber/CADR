"""Retrain only the StackCube dynamics from the reviewed candidate A replay."""

from __future__ import annotations

import argparse
from hashlib import sha256 as hash_bytes
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import fmean, pstdev
import subprocess
import sys
from time import perf_counter

from run_t6_batch import DIGEST, read_json, sha256, write_receipt
from verify_stackcube_equivalence import (
    ARCHIVE_PINS,
    DATASET_ID,
    METADATA_SHA256,
    NOT_EQUIVALENT,
    checked_result,
    file_identity,
    finite_mse,
    pinned_identity,
    split_counts,
    split_on_training_device,
    validation_runtime,
)


ROOT = Path(__file__).resolve().parents[2]
STAGE = "stackcube_v2_retrain"
SEEDS = (101, 102, 103, 104, 105)
DATASET_PATH = (
    Path("data/maniskill/processed") / DATASET_ID.removeprefix("maniskill/")
    / "trajectory.state.pd_ee_delta_pos.physx_cpu.h5"
)
REPORT_DIR = Path("results/revision/StackCube_v2")
E4_REPORT = Path("results/revision/E4/stackcube_equivalence.json")
E4_REPORT_SHA256 = "10890b0ef0cdfb5a69bd62db329020691fd6a4f4b0b223096e98f8d67200d4f6"
CANDIDATE_BYTES = 55_903_369
CANDIDATE_SHA256 = "9f617dc3b3f2b6759231deea00f1e8aa5fb0a559e6ec425ee88ec42491aae3f9"
NORMALIZATION = {
    "state_mean_sha256": "414b47e8aed2da19edc0a33045c8b096d1d3fdd677661287b8b6dcdb82e7ce5d",
    "state_std_sha256": "db65013a68316cc3e19b4465dabc3fb6d97239f8979e0f85ef8c82bdda3abce4",
}
TRAINING_STEPS = 20_000
ENSEMBLE_SIZE = 5
ROLLOUT_HORIZON = 8
QUALITY_FACTOR = 1.25
METRICS = ("validation_mse", "validation_multistep_mse")
TRAINING_CONFIG = {
    "dataset_id": DATASET_ID,
    "dataset_path": DATASET_PATH.as_posix(),
    "dataset_type": "maniskill",
    "device": "cuda",
    "dynamics_batch_size": 512,
    "dynamics_hidden_dims": [256, 256],
    "dynamics_learning_rate": 0.0003,
    "dynamics_training_steps": TRAINING_STEPS,
    "ensemble_size": ENSEMBLE_SIZE,
    "max_delay": ROLLOUT_HORIZON,
}


def checkpoint_path(seed: int) -> Path:
    return Path(f"runs/revision_v2_dp_dynamics_stackcube_seed{seed}/dynamics_checkpoint.pt")


def verify_candidate(project_root: Path) -> dict:
    dataset = project_root / DATASET_PATH
    metadata = dataset.with_suffix(".json")
    hdf5_pin = pinned_identity(dataset, CANDIDATE_BYTES, CANDIDATE_SHA256)
    metadata_pin = file_identity(metadata)
    if metadata_pin["sha256"] != METADATA_SHA256:
        raise ValueError("StackCube candidate A metadata SHA-256 differs")
    return {
        "hdf5": {"path": DATASET_PATH.as_posix(), **hdf5_pin},
        "metadata": {"path": DATASET_PATH.with_suffix(".json").as_posix(), **metadata_pin},
    }


def verify_config(config: dict, archived_config: dict, seed: int) -> None:
    # JSON comparison rejects type drift (e.g. bool versus int) as well as changed keys.
    canonical = json.dumps(config, sort_keys=True, allow_nan=False)
    if canonical != json.dumps(archived_config, sort_keys=True, allow_nan=False):
        raise ValueError(f"seed {seed}: v1 configuration differs from the archived checkpoint")
    if (
        seed not in SEEDS or type(config.get("seed")) is not int or config["seed"] != seed
        or any(type(config.get(key)) is not type(value) or config[key] != value
               for key, value in TRAINING_CONFIG.items())
    ):
        raise ValueError(f"seed {seed}: configuration differs from the locked StackCube training settings")


def load_references(project_root: Path) -> dict[int, dict]:
    path = project_root / E4_REPORT
    if sha256(path) != E4_REPORT_SHA256:
        raise ValueError("Reviewed E4 StackCube evidence SHA-256 differs")
    report = read_json(path)
    if (
        checked_result(report) != NOT_EQUIVALENT
        or report["candidate_a"] != {
            "bytes": CANDIDATE_BYTES, "sha256": CANDIDATE_SHA256, "metadata_sha256": METADATA_SHA256,
        }
        or tuple(row["training_seed"] for row in report["seeds"]) != SEEDS
    ):
        raise ValueError("Archived StackCube references differ from the approved plan")
    return {row["training_seed"]: row for row in report["seeds"]}


def check_structure(row: dict, archived_split: dict) -> None:
    if split_counts(row["episode_split"]) != split_counts(archived_split):
        raise ValueError("Whole-episode split differs from v1")
    if row["normalization"] != NORMALIZATION:
        raise ValueError("Candidate A normalization fingerprints differ")
    if (
        (row["state_dim"], row["action_dim"], row["training_steps"], row["multistep_rollout_horizon"])
        != (48, 4, TRAINING_STEPS, ROLLOUT_HORIZON)
        or row["parameters_finite"] is not True
    ):
        raise ValueError("Unexpected dynamics dimensions, steps, validation horizon, or nonfinite weights")
    members = row["member_validation_mse"]
    ensemble_mse = finite_mse(row["ensemble_prediction_mse"])
    if len(members) != ENSEMBLE_SIZE or any(finite_mse(value) > 5 * ensemble_mse for value in members):
        raise ValueError("Expected five finite ensemble members within the 5× validation MSE bound")


def quality_gate(rows: dict[int, dict]) -> dict:
    if set(rows) != set(SEEDS):
        raise ValueError("The quality gate requires all five locked seeds")
    checks = {}
    for key in METRICS:
        new = [finite_mse(rows[seed][key]) for seed in SEEDS]
        archived = [finite_mse(rows[seed]["archived"][key]) for seed in SEEDS]
        checks[key] = {}
        for name, reduce in (("mean", fmean), ("max", max)):
            value, baseline = reduce(new), reduce(archived)
            limit = QUALITY_FACTOR * baseline
            checks[key][name] = {
                "value": value, "archived": baseline, "limit": limit, "passed": value <= limit,
            }
    return {"passed": all(check["passed"] for metric in checks.values() for check in metric.values()), **checks}


def load_reviewed_checkpoints(project_root: Path, approved_lock_sha256: str) -> dict[int, dict]:
    """Return only new dynamics pins from a separately reviewed, hash-pinned lock.

    The subsequent experiment must pin this lock's SHA-256 in its implementation.
    Claude supplies the lock after reviewing the passing retrain_summary.json.
    """
    if not isinstance(approved_lock_sha256, str) or not DIGEST.fullmatch(approved_lock_sha256):
        raise ValueError("An approved StackCube retrain lock SHA-256 is required")
    directory = project_root / REPORT_DIR
    lock_path = directory / "review_lock.json"
    if sha256(lock_path) != approved_lock_sha256:
        raise ValueError("StackCube retrain review lock SHA-256 differs")
    lock = read_json(lock_path)
    summary_path = directory / "retrain_summary.json"
    if (
        lock.get("schema_version") != 1 or lock.get("stage") != STAGE
        or lock.get("status") != "reviewed" or lock.get("reviewed_by") != "Claude"
        or lock.get("retrain_summary_sha256") != sha256(summary_path)
    ):
        raise ValueError("StackCube retrain lock does not approve this exact summary")
    summary = read_json(summary_path)
    seed_keys = {str(seed) for seed in SEEDS}
    if (
        summary.get("stage") != STAGE or summary.get("status") != "passed"
        or any(summary["quality_gates"][gate]["passed"] is not True for gate in ("structure", "error"))
        or set(summary["seeds"]) != seed_keys or set(lock["checkpoints"]) != seed_keys
    ):
        raise ValueError("StackCube review lock requires all five seeds and both passing gates")
    checkpoints = {}
    for seed in SEEDS:
        relative = checkpoint_path(seed)
        pin = lock["checkpoints"][str(seed)]
        if (
            pin != summary["seeds"][str(seed)]["checkpoint"]
            or set(pin) != {"path", "sha256", "bytes"}
            or pin["path"] != relative.as_posix()
            or type(pin["bytes"]) is not int or pin["bytes"] <= 0
            or not isinstance(pin["sha256"], str) or not DIGEST.fullmatch(pin["sha256"])
        ):
            raise ValueError(f"seed {seed}: review lock differs from the new StackCube dynamics pin")
        path = project_root / relative
        if path.resolve() != path.absolute():
            raise ValueError(f"seed {seed}: reviewed checkpoint must be in its new run directory")
        pinned_identity(path, pin["bytes"], pin["sha256"])
        checkpoints[seed] = pin
    return checkpoints


def training_inputs(project_root: Path, references: dict[int, dict]) -> dict[int, tuple]:
    import torch

    inputs = {}
    for seed, reference in references.items():
        config_path = Path(f"configs/generated_formal_v1_stackcube_synthetic_seed{seed}.json")
        archive = Path(f"runs/formal_v1_dp_dynamics_stackcube_seed{seed}/dynamics_checkpoint.pt")
        size, digest, _, _ = ARCHIVE_PINS[seed]
        identity = pinned_identity(project_root / archive, size, digest)
        if identity != reference["checkpoint"]:
            raise ValueError(f"seed {seed}: archived checkpoint differs from reviewed evidence")
        # Verified archived files include NumPy and Python RNG state.
        payload = torch.load(project_root / archive, map_location="cpu", weights_only=False)
        raw = (project_root / config_path).read_bytes()
        config = json.loads(raw)
        verify_config(config, payload["config"], seed)
        inputs[seed] = (config, {"path": config_path.as_posix(), "sha256": hash_bytes(raw).hexdigest()})
    return inputs


def member_metrics(dynamics, dataset, validation_indices, batch_size: int) -> dict:
    """Measure every member and the mean predictor on the full validation split."""
    import torch

    totals = [0.0] * ENSEMBLE_SIZE
    ensemble_total = 0.0
    count = 0
    with torch.inference_mode():
        for indices in validation_indices.split(batch_size):
            targets = dataset.next_observations[indices]
            predicted = dynamics.predict_next_members(dataset.observations[indices], dataset.actions[indices])
            sums = (predicted - targets).square().sum(dim=(1, 2)).tolist()
            totals = [left + right for left, right in zip(totals, sums, strict=True)]
            ensemble_total += float((predicted.mean(dim=0) - targets).square().sum())
            count += targets.numel()
    members = [finite_mse(total / count) for total in totals]
    return {
        "member_validation_mse": members,
        "member_validation_mse_range": [min(members), max(members)],
        "member_validation_mse_population_std": pstdev(members),
        "ensemble_prediction_mse": finite_mse(ensemble_total / count),
    }


def inspect_run(
    project_root: Path, seed: int, config: dict, reference: dict, *, source_sha256: str, runtime: dict,
) -> dict:
    import torch
    from dt_corl_delay.dynamics import DeltaDynamicsEnsemble
    from dt_corl_delay.offline_data import load_offline_transitions

    relative = checkpoint_path(seed)
    path = project_root / relative
    output = path.parent
    checkpoint = {"path": relative.as_posix(), **file_identity(path)}
    summary = read_json(output / "summary.json")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    verify_config(read_json(output / "config.json"), config, seed)
    verify_config(payload["config"], config, seed)
    steps = payload["step"]
    last_log = json.loads((output / "dynamics_training.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    metrics = summary["dynamics_validation"]
    split = split_counts(summary["episode_split"])
    horizon = metrics["validation_rollout_horizon"]
    trainer_runtime = {"torch": runtime["torch"], "cuda": runtime["cuda"], "device": runtime["gpu"]}
    if (
        summary["local_source_provenance"]["tree_sha256"] != source_sha256
        or summary["runtime"] != trainer_runtime
    ):
        raise ValueError("Trainer source or device differs from the verified parent process")
    if (
        type(steps) is not int or steps != TRAINING_STEPS or last_log["step"] != steps
        or summary["base_checkpoint"] is not None or summary["evaluations"] != {}
        or metrics["deterministic_full_validation_split"] is not True
        or metrics["deterministic_full_multistep_validation_split"] is not True
        or metrics["validation_transitions_evaluated"] != split["validation_transitions"]
        or horizon != ROLLOUT_HORIZON
        or type(metrics["validation_sequences_evaluated"]) is not int
        or metrics["validation_sequences_evaluated"] <= 0
    ):
        raise ValueError("Training did not finish the locked dynamics-only, full-validation protocol")
    for name, value in metrics.items():
        if "mse" in name or "disagreement" in name:
            for item in value if isinstance(value, list) else (value,):
                finite_mse(item)

    state = payload["dynamics"]
    state_dim, action_dim, ensemble_size = (state[key] for key in ("state_dim", "action_dim", "ensemble_size"))
    if (state_dim, action_dim, ensemble_size) != (48, 4, ENSEMBLE_SIZE):
        raise ValueError("Unexpected checkpoint dimensions or ensemble size")
    if not all(torch.isfinite(tensor).all().item() for tensor in state["members"].values()):
        raise ValueError("Nonfinite StackCube dynamics weights")
    device = torch.device(config["device"])
    dataset = load_offline_transitions({**config, "dataset_path": str(project_root / DATASET_PATH)}, device)
    if (
        dataset.metadata["dataset_sha256"] != CANDIDATE_SHA256
        or dataset.metadata["metadata_sha256"] != METADATA_SHA256
    ):
        raise ValueError("StackCube dataset identity changed during training or diagnostics")
    counts, _, validation_indices = split_on_training_device(dataset.episode_ids, seed)
    if counts != split:
        raise ValueError("Recomputed validation split differs from the trainer")
    normalization = {
        f"{key}_sha256": hash_bytes(getattr(dataset, key).cpu().contiguous().numpy().tobytes()).hexdigest()
        for key in ("state_mean", "state_std")
    }
    dynamics = DeltaDynamicsEnsemble(
        state_dim=state_dim, action_dim=action_dim, ensemble_size=ensemble_size,
        hidden_dims=config["dynamics_hidden_dims"], learning_rate=config["dynamics_learning_rate"], device=device,
    )
    dynamics.load_checkpoint(state)
    dynamics.eval()
    archived = {key: finite_mse(reference[key]["archived"]) for key in METRICS}
    observed = {key: finite_mse(metrics[key]) for key in METRICS}
    return {
        "checkpoint": checkpoint, "episode_split": split, "normalization": normalization,
        "state_dim": state_dim, "action_dim": action_dim, "training_steps": steps,
        "parameters_finite": True, "multistep_rollout_horizon": horizon,
        "validation_sequences_evaluated": metrics["validation_sequences_evaluated"],
        "final_training_loss": finite_mse(last_log["dynamics_loss"]),
        "validation_disagreement": finite_mse(metrics["validation_disagreement"]),
        "validation_multistep_disagreement": finite_mse(metrics["validation_multistep_disagreement"]),
        "dynamics_training_seconds": finite_mse(summary["dynamics_training_seconds"]),
        "archived": archived, "new_to_archived_ratio": {key: observed[key] / archived[key] for key in METRICS},
        **observed, **member_metrics(dynamics, dataset, validation_indices, config["validation_batch_size"]),
    }


def report_text(result: dict) -> str:
    lines = [
        "# StackCube v2 dynamics retraining", "",
        f"Status: `{result['status']}`.", "",
        "| Seed | One-step MSE | v1 | New/v1 | 8-step MSE | v1 | New/v1 | Final loss | Wall s |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for seed, row in result["seeds"].items():
        numbers = [
            value for key in METRICS
            for value in (row[key], row["archived"][key], row["new_to_archived_ratio"][key])
        ]
        lines.append("| " + " | ".join([
            seed, *(f"{value:.8g}" for value in numbers), f"{row['final_training_loss']:.8g}",
            f"{row['wall_seconds']:.1f}",
        ]) + " |")
    structure, quality = (result["quality_gates"][key] for key in ("structure", "error"))
    lines.extend([
        "", f"Structure gate: {structure['passed']}.",
        f"Error gate: {quality['passed']}.",
        "", "The 1.25× checks use the archived full-split metric (mean member MSE). "
        "The 5× member check uses the full-split MSE of the ensemble-mean prediction.",
    ])
    if all(metric in quality for metric in METRICS):
        lines.extend([
            "", "| Metric | Statistic | Observed | Archived | 1.25× limit | Passed |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ])
        for key, metric in zip(METRICS, ("One-step MSE", "8-step MSE"), strict=True):
            for statistic, row in quality[key].items():
                lines.append(
                    f"| {metric} | {statistic} | {row['value']:.8g} | {row['archived']:.8g} | "
                    f"{row['limit']:.8g} | {row['passed']} |"
                )
    if result["seeds"]:
        lines.extend([
            "", "| Seed | Train/validation episodes | Train/validation transitions | Member MSE range | "
            "Member MSE SD | Predictive disagreement |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for seed, row in result["seeds"].items():
            split = row["episode_split"]
            low, high = row["member_validation_mse_range"]
            lines.append(
                f"| {seed} | {split['training_episodes']}/{split['validation_episodes']} | "
                f"{split['training_transitions']}/{split['validation_transitions']} | {low:.8g}–{high:.8g} | "
                f"{row['member_validation_mse_population_std']:.8g} | {row['validation_disagreement']:.8g} |"
            )
    lines.extend(["", "Normalization fingerprints, each member's MSE, and checkpoint pins are in "
                  "`retrain_summary.json`."])
    if "failure" in result:
        failure = result["failure"]
        lines.extend(["", f"Stopped in `{failure['phase']}` ({failure['type']})."])
    return "\n".join([*lines, ""])


def run(project_root: Path) -> dict:
    from dt_corl_delay.provenance import package_source_provenance, verify_package_source_unchanged

    project_root = project_root.resolve()
    summary_path = project_root / REPORT_DIR / "retrain_summary.json"
    report_path = summary_path.with_name("retrain_report.md")
    for path in (summary_path, report_path, *(project_root / checkpoint_path(seed).parent for seed in SEEDS)):
        if path.exists() or path.resolve() != path:
            raise FileExistsError(f"Retaining existing or redirected output: {path.relative_to(project_root)}")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("x", encoding="utf-8") as reservation:
        reservation.write('{"status": "running"}\n')
    result = {
        "stage": STAGE, "schema_version": 1, "status": "running", "seeds": {},
        "quality_gates": {"structure": {"passed": None}, "error": {"passed": None}},
    }
    phase = "input_verification"
    current_seed = None
    try:
        git = ["git", "-C", str(project_root)]
        result["git_commit"] = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        subprocess.check_output(
            [*git, "ls-files", "--error-unmatch", "--", "scripts/revision/retrain_stackcube_dynamics.py"],
            text=True,
        )
        if subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError("StackCube retraining requires an unmodified tracked checkout")
        source = package_source_provenance()
        result["source_tree_sha256"] = source["tree_sha256"]
        result["candidate"] = verify_candidate(project_root)
        references = load_references(project_root)
        result["e4_equivalence_report_sha256"] = E4_REPORT_SHA256
        inputs = training_inputs(project_root, references)
        result["runtime"] = {
            **validation_runtime(), "python": sys.version.split()[0],
            "numpy": version("numpy"), "h5py": version("h5py"),
            "nvidia_gpu_profile": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                text=True,
            ).strip(),
        }
        write_receipt(summary_path, result)
        env = {**os.environ, "DT_CORL_PROJECT_ROOT": str(project_root), "PYTHONPATH": str(project_root / "src")}
        for seed in SEEDS:
            current_seed = seed
            phase = "training"
            config, pin = inputs[seed]
            verify_candidate(project_root)
            if sha256(project_root / pin["path"]) != pin["sha256"]:
                raise ValueError("v1 configuration changed before training")
            start = perf_counter()
            subprocess.run([
                sys.executable, "-B", "-m", "dt_corl_delay.train_cadr", "--dynamics-only",
                "--config", pin["path"], "--output", str(checkpoint_path(seed).parent),
            ], cwd=project_root, env=env, check=True)
            wall_seconds = perf_counter() - start
            phase = "structure_gate"
            verify_package_source_unchanged(source)
            if sha256(project_root / pin["path"]) != pin["sha256"]:
                raise ValueError("v1 configuration changed during training")
            row = inspect_run(
                project_root, seed, config, references[seed],
                source_sha256=result["source_tree_sha256"], runtime=result["runtime"],
            )
            result["seeds"][str(seed)] = {
                **row, "wall_seconds": wall_seconds, "config": pin,
                "v1_checkpoint": references[seed]["checkpoint"],
            }
            check_structure(row, references[seed]["episode_split"]["archived"])
            write_receipt(summary_path, result)
        result["quality_gates"]["structure"]["passed"] = True
        phase = "error_gate"
        current_seed = None
        result["quality_gates"]["error"] = quality_gate({int(seed): row for seed, row in result["seeds"].items()})
        if not result["quality_gates"]["error"]["passed"]:
            raise ValueError("One-step or eight-step MSE exceeds the locked 1.25× mean/max bound")
        result["status"] = "passed"
    except (Exception, KeyboardInterrupt) as error:
        result["status"] = "failed"
        if phase == "structure_gate":
            result["quality_gates"]["structure"]["passed"] = False
        result["failure"] = {"phase": phase, "seed": current_seed, "type": type(error).__name__}
        raise
    finally:
        write_receipt(summary_path, result)
        with report_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(report_text(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project_root.resolve() / "src"))
    run(args.project_root)


if __name__ == "__main__":
    main()
