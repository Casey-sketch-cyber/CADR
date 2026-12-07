#!/usr/bin/env python3
"""Verify regenerated StackCube demonstrations before any E4 task rollouts."""

from __future__ import annotations

import argparse
from hashlib import sha256 as hash_bytes
import math
from pathlib import Path
import re
import sys

from run_t6_batch import DIGEST, read_json, sha256, write_receipt


STAGE = "e4_stackcube_equivalence"
EQUIVALENT = "regenerated_content_equivalent"
NOT_EQUIVALENT = "not_equivalent"
UNVERIFIABLE = "unable_to_verify"
RELATIVE_MSE_LIMIT = 0.001
SPLIT_METHOD = "whole_episode_random_90_10"
COUNT_FIELDS = (
    "training_episodes", "validation_episodes", "training_transitions", "validation_transitions",
)
DATASET_ID = "maniskill/StackCube-v1/motionplanning_state_official_dp_v3_0_1"
METADATA_SHA256 = "6a0eab8e732de0033e9f67fbcf3595bb3254fba3416a005a67cba556519325ca"
ORIGINAL_DATASET_SHA256 = "c7a185b97690c89349139aa349b19fa933394f7978a05b9fe6ec4d7a372f8e9d"
ORIGINAL_RUN_MANIFEST_SHA256 = "0aa3f44ab8efcc42890aea6cad0ae02bfca1af3b0643231cb415bcafc04cb93e"
TRAJECTORY_KEY = re.compile(r"traj_[0-9]+")

# Pins from the frozen E4 plan and the retained v1 training integrity manifests.
# Tuple fields are checkpoint size and SHA, then archived summary size and SHA.
ARCHIVE_PINS = {
    101: (
        5556837, "eace75dcc581ae2e82b31d5bbc4eee46eab5aba41086070e19f64a2918fcb30f",
        6477, "14dd3c1aca324cd10d3b18bbfea8a660c38114dfa4c388364445d959aa425dd2",
    ),
    102: (
        5556901, "2eaaa68a4e78a812f2ff8c2a219eaa852e693c6c8bca3ac38726de1807cd18c0",
        6467, "7a68ef53ffe5960fe49a7272d05ca6b33a6a154ffc590bdafcfe5f0b1b43b6f8",
    ),
    103: (
        5556837, "f38fa4d9b86bd5f9b78b9b288b228e6760a946c5f156870e1ab6d05d2396c2c2",
        6468, "76f9ad1ff5da32ab2c83983787d4f3a3b851eee6a3661a61d394576975e360a3",
    ),
    104: (
        5556773, "0c6e7218a3f3819a8c196b282fcd7f4431ee151fc5f6b5144643419ee12b9db1",
        6482, "4a8f22a7a539dcd75ee901c3d0390e7fe5ca4a9976dea995887f02d2381f2599",
    ),
    105: (
        5556901, "2f2673450c7767da27cbdf7490c3b7348cf46cba7041020b9ad39018a96e0197",
        6485, "bd619990b820f796e690570b1f750e07cf9de144116d173bd9c0a9b199b49c96",
    ),
}


def file_identity(path: Path) -> dict:
    return {"sha256": sha256(path), "bytes": path.stat().st_size}


def pinned_identity(path: Path, size: int, digest: str) -> dict:
    identity = file_identity(path)
    if identity != {"sha256": digest, "bytes": size}:
        raise ValueError(f"size or SHA-256 does not match pinned {path.name}")
    return identity


def replay_layout(handle) -> dict:
    keys = sorted(handle.keys())
    if not keys or any(not TRAJECTORY_KEY.fullmatch(key) for key in keys):
        raise ValueError("expected nonempty HDF5 trajectory groups")
    layouts = {}
    for key in keys:
        obs, actions = handle[key]["obs"], handle[key]["actions"]
        if (
            len(obs.shape) != 2 or len(actions.shape) != 2
            or min(actions.shape) <= 0 or obs.shape[1] <= 0
            or obs.shape[0] != actions.shape[0] + 1
            or obs.dtype.kind != "f" or actions.dtype.kind != "f"
        ):
            raise ValueError(f"invalid observation or action layout for {key}")
        layouts[key] = (obs.shape, actions.shape)
    return layouts


def layout_summary(layouts: dict) -> dict:
    return {
        "trajectory_keys_sha256": hash_bytes("\n".join(layouts).encode("ascii")).hexdigest(),
        "episodes": len(layouts),
        "transitions": sum(actions[0] for _, actions in layouts.values()),
        "state_dimensions": sorted({observations[1] for observations, _ in layouts.values()}),
        "action_dimensions": sorted({actions[1] for _, actions in layouts.values()}),
    }


def compare_replays(candidate_a: Path, candidate_b: Path) -> dict:
    """Compare decoded observation bytes without comparing HDF5 container layout."""
    import h5py

    with h5py.File(candidate_a, "r") as a, h5py.File(candidate_b, "r") as b:
        a_layout, b_layout = replay_layout(a), replay_layout(b)
        keys_match = a_layout.keys() == b_layout.keys()
        shared_keys = sorted(a_layout.keys() & b_layout.keys())
        mismatch_count = 0
        first_mismatch = None
        for key in shared_keys:
            a_obs, b_obs = a[key]["obs"], b[key]["obs"]
            if (
                a_obs.shape != b_obs.shape or a_obs.dtype != b_obs.dtype
                or a_obs[...].tobytes() != b_obs[...].tobytes()
            ):
                mismatch_count += 1
                if first_mismatch is None:
                    first_mismatch = key
    layout_match = a_layout == b_layout
    obs_match = keys_match and mismatch_count == 0
    return {
        "passed": layout_match and obs_match,
        "trajectory_keys_match": keys_match,
        "trajectory_layouts_match": layout_match,
        "observations_bitwise_equal": obs_match,
        "observation_arrays_compared": len(shared_keys),
        "observation_arrays_mismatched": mismatch_count,
        "first_observation_mismatch": first_mismatch,
        "a": layout_summary(a_layout),
        "b": layout_summary(b_layout),
    }


def finite_mse(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("validation MSE must be finite and nonnegative")
    return float(value)


def metric_evidence(archived: float, recomputed: float, *, decisive: bool) -> dict:
    archived, recomputed = finite_mse(archived), finite_mse(recomputed)
    difference = abs(recomputed - archived)
    relative = difference / archived if archived else (0.0 if difference == 0.0 else None)
    if relative is not None and not math.isfinite(relative):
        relative = None
    evidence = {"archived": archived, "recomputed": recomputed, "relative_difference": relative}
    if decisive:
        evidence["within_threshold"] = relative is not None and relative <= RELATIVE_MSE_LIMIT
    return evidence


def split_counts(info: dict) -> dict:
    counts = {key: info[key] for key in COUNT_FIELDS}
    if info["method"] != SPLIT_METHOD or any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError("invalid whole-episode validation split")
    return {"method": SPLIT_METHOD, **counts}


def load_reference(archives_root: Path, seed: int) -> tuple[dict, dict, dict]:
    path = archives_root / f"formal_v1_dp_dynamics_stackcube_seed{seed}" / "summary.json"
    _, _, expected_bytes, expected_sha = ARCHIVE_PINS[seed]
    identity = pinned_identity(path, expected_bytes, expected_sha)
    summary = read_json(path)
    split = split_counts(summary["episode_split"])
    metrics = summary["dynamics_validation"]
    for key in ("validation_mse", "validation_multistep_mse"):
        finite_mse(metrics[key])
    if (
        metrics["deterministic_full_validation_split"] is not True
        or metrics["deterministic_full_multistep_validation_split"] is not True
        or metrics["validation_transitions_evaluated"] != split["validation_transitions"]
        or type(metrics["validation_rollout_horizon"]) is not int
        or metrics["validation_rollout_horizon"] <= 0
    ):
        raise ValueError("archive does not record full one-step and multistep validation")
    return identity, split, metrics


def split_on_training_device(episode_ids, seed: int):
    """Reproduce the v1 training split without sampling on a CPU generator."""
    import torch

    device = episode_ids.device
    split_generator = torch.Generator(device=device).manual_seed(seed + 303)
    unique_ids = torch.unique(episode_ids, sorted=True)
    permutation = unique_ids[torch.randperm(unique_ids.numel(), generator=split_generator, device=device)]
    validation_count = max(1, int(round(unique_ids.numel() * 0.1)))
    validation_ids = permutation[:validation_count]
    training_ids = permutation[validation_count:]
    training_indices = torch.nonzero(torch.isin(episode_ids, training_ids), as_tuple=False).squeeze(1)
    validation_indices = torch.nonzero(torch.isin(episode_ids, validation_ids), as_tuple=False).squeeze(1)
    counts = split_counts({
        "method": SPLIT_METHOD,
        "training_episodes": int(training_ids.numel()), "validation_episodes": int(validation_ids.numel()),
        "training_transitions": int(training_indices.numel()),
        "validation_transitions": int(validation_indices.numel()),
    })
    return counts, validation_ids, validation_indices


def validation_runtime() -> dict:
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "Tesla T4":
        raise RuntimeError("StackCube equivalence requires a CUDA Tesla T4")
    return {"gpu": "Tesla T4", "torch": str(torch.__version__), "cuda": torch.version.cuda}


def recompute_seed(
    project_root: Path, candidate: Path, seed: int, reference: tuple, expected_candidate: dict,
) -> dict:
    import torch
    from dt_corl_delay.dynamics import DeltaDynamicsEnsemble
    from dt_corl_delay.offline_data import load_offline_transitions
    from dt_corl_delay.train_cadr import _full_multistep_validation_metrics, _full_validation_metrics

    archived_summary, archived_split, archived_metrics = reference
    device = torch.device("cuda")
    checkpoint = project_root / f"runs/formal_v1_dp_dynamics_stackcube_seed{seed}/dynamics_checkpoint.pt"
    expected_bytes, expected_sha, _, _ = ARCHIVE_PINS[seed]
    checkpoint_identity = pinned_identity(checkpoint, expected_bytes, expected_sha)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    config = payload["config"]
    if (
        config["seed"] != seed or config["device"] != "cuda" or config["dataset_id"] != DATASET_ID
        or config["dataset_type"] != "maniskill" or config["max_delay"] != archived_metrics["validation_rollout_horizon"]
    ):
        raise ValueError("checkpoint configuration does not match original StackCube training")
    dataset = load_offline_transitions({**config, "dataset_path": str(candidate.resolve())}, device)
    if (
        dataset.metadata["dataset_sha256"] != expected_candidate["sha256"]
        or dataset.metadata["metadata_sha256"] != METADATA_SHA256
    ):
        raise ValueError("dynamics dataset identity changed during verification")
    normalization = {}
    for key in ("state_mean", "state_std"):
        values = getattr(dataset, key).detach().cpu().contiguous().numpy()
        normalization[f"{key}_sha256"] = hash_bytes(values.tobytes()).hexdigest()
    counts, validation_ids, validation_indices = split_on_training_device(dataset.episode_ids, seed)
    dynamics = DeltaDynamicsEnsemble(
        state_dim=dataset.metadata["state_dim"], action_dim=dataset.metadata["action_dim"],
        hidden_dims=tuple(config["dynamics_hidden_dims"]), ensemble_size=config["ensemble_size"],
        learning_rate=config["dynamics_learning_rate"], device=device,
    )
    dynamics.load_checkpoint(payload["dynamics"])
    dynamics.eval()
    batch_size = config["validation_batch_size"]
    one_step = _full_validation_metrics(dynamics, dataset, validation_indices, batch_size)
    multi_step = _full_multistep_validation_metrics(
        dynamics, dataset, validation_ids, config["max_delay"], batch_size,
    )
    match = counts == archived_split
    validation_mse = metric_evidence(archived_metrics["validation_mse"], one_step["validation_mse"], decisive=True)
    return {
        "training_seed": seed,
        "checkpoint": checkpoint_identity,
        "archived_summary": archived_summary,
        "episode_split": {"archived": archived_split, "recomputed": counts, "match": match},
        "validation_mse": validation_mse,
        "validation_multistep_mse": metric_evidence(
            archived_metrics["validation_multistep_mse"], multi_step["validation_multistep_mse"], decisive=False,
        ),
        "multistep_rollout_horizon": multi_step["validation_rollout_horizon"],
        "multistep_sequences_evaluated": multi_step["validation_sequences_evaluated"],
        "normalization": normalization,
        "passed": match and validation_mse["within_threshold"],
    }


def original_manifest_comparison(archives_root: Path, replay_comparison: dict) -> dict:
    path = archives_root / "formal_v1_dp_stackcube_seed101" / "run_manifest.json"
    if not path.is_file():
        return {"status": "unavailable"}
    identity = file_identity(path)
    if identity["sha256"] != ORIGINAL_RUN_MANIFEST_SHA256:
        return {"status": "hash_mismatch", "identity": identity}
    dataset = read_json(path)["dataset"]
    archived = {key: dataset[key] for key in ("sha256", "metadata_sha256", "episodes_in_metadata")}
    return {
        "status": "checked", "identity": identity, "archived_dataset": archived,
        "episode_count_matches_candidate_a": archived["episodes_in_metadata"] == replay_comparison["a"]["episodes"],
    }


def checked_result(report: dict) -> str:
    """Check the classification and all decisive evidence in a completed report."""
    if (
        type(report["schema_version"]) is not int or report["schema_version"] != 1
        or report["stage"] != STAGE or report["original_dataset_sha256"] != ORIGINAL_DATASET_SHA256
    ):
        raise ValueError("invalid StackCube equivalence report schema")
    if type(report["errors"]) is not list or report["relative_mse_limit"] != RELATIVE_MSE_LIMIT:
        raise ValueError("invalid StackCube verification conditions")
    if report["errors"]:
        if report["status"] != UNVERIFIABLE or any(
            not isinstance(entry, dict)
            or not all(isinstance(entry.get(key), str) for key in ("scope", "error", "detail"))
            for entry in report["errors"]
        ):
            raise ValueError("verification errors require the unable_to_verify status")
        return UNVERIFIABLE
    runtime = report["runtime"]
    if runtime["gpu"] != "Tesla T4" or not all(
        isinstance(runtime[key], str) and runtime[key] for key in ("torch", "cuda")
    ):
        raise ValueError("missing CUDA T4 verification")
    for label in ("candidate_a", "candidate_b"):
        candidate = report[label]
        if not DIGEST.fullmatch(candidate["sha256"]) or type(candidate["bytes"]) is not int or candidate["bytes"] <= 0:
            raise ValueError(f"missing candidate identity for {label}")
    if report["candidate_a"]["metadata_sha256"] != METADATA_SHA256:
        raise ValueError("candidate A metadata identity differs from E4")
    compare = report["replay_comparison"]
    for key in ("trajectory_keys_match", "trajectory_layouts_match", "observations_bitwise_equal"):
        if type(compare[key]) is not bool:
            raise ValueError("invalid replay comparison")
    replay_passed = all(compare[key] for key in (
        "trajectory_keys_match", "trajectory_layouts_match", "observations_bitwise_equal",
    ))
    if compare["passed"] is not replay_passed or (
        replay_passed and (
            compare["a"] != compare["b"] or compare["observation_arrays_mismatched"] != 0
            or compare["observation_arrays_compared"] != compare["a"]["episodes"]
            or compare["first_observation_mismatch"] is not None
        )
    ):
        raise ValueError("inconsistent candidate replay evidence")
    layout = compare["a"]
    rows = report["seeds"]
    if [row["training_seed"] for row in rows] != list(ARCHIVE_PINS):
        raise ValueError("verification must cover each ordered frozen seed 101 through 105")
    for seed, row in zip(ARCHIVE_PINS, rows, strict=True):
        ckpt_size, ckpt_hash, summary_size, summary_hash = ARCHIVE_PINS[seed]
        if (
            row["checkpoint"] != {"sha256": ckpt_hash, "bytes": ckpt_size}
            or row["archived_summary"] != {"sha256": summary_hash, "bytes": summary_size}
        ):
            raise ValueError(f"seed {seed} lacks pinned checkpoint and archive evidence")
        split = row["episode_split"]
        recomputed_split = split_counts(split["recomputed"])
        matches = split_counts(split["archived"]) == recomputed_split
        if (
            recomputed_split["training_episodes"] + recomputed_split["validation_episodes"] != layout["episodes"]
            or recomputed_split["training_transitions"] + recomputed_split["validation_transitions"] != layout["transitions"]
        ):
            raise ValueError(f"seed {seed} does not cover candidate A")
        if (
            type(row["multistep_rollout_horizon"]) is not int or row["multistep_rollout_horizon"] <= 0
            or type(row["multistep_sequences_evaluated"]) is not int or row["multistep_sequences_evaluated"] <= 0
            or not all(DIGEST.fullmatch(row["normalization"][f"{key}_sha256"]) for key in ("state_mean", "state_std"))
        ):
            raise ValueError(f"seed {seed} lacks multistep and normalization evidence")
        one_step = row["validation_mse"]
        multi_step = row["validation_multistep_mse"]
        expected_one_step = metric_evidence(one_step["archived"], one_step["recomputed"], decisive=True)
        expected_multi_step = metric_evidence(multi_step["archived"], multi_step["recomputed"], decisive=False)
        if (
            split["match"] is not matches
            or one_step != expected_one_step or multi_step != expected_multi_step
            or row["passed"] is not (matches and expected_one_step["within_threshold"])
        ):
            raise ValueError(f"seed {seed} contains inconsistent validation evidence")
    expected_status = EQUIVALENT if replay_passed and all(row["passed"] for row in rows) else NOT_EQUIVALENT
    if report["status"] != expected_status:
        raise ValueError("StackCube classification contradicts the decisive evidence")
    return expected_status


def validate_passed_report(report: dict) -> dict:
    """Return the locked HDF5 pin after strictly checking a passing report."""
    try:
        if checked_result(report) != EQUIVALENT:
            raise ValueError("StackCube has not passed content equivalence")
    except (KeyError, TypeError) as error:
        raise ValueError("invalid StackCube equivalence evidence") from error
    return {key: report["candidate_a"][key] for key in ("sha256", "bytes")}


def verify(project_root: Path, candidate_a: Path, candidate_b: Path, archives_root: Path) -> dict:
    report = {
        "schema_version": 1, "stage": STAGE, "relative_mse_limit": RELATIVE_MSE_LIMIT,
        "original_dataset_sha256": ORIGINAL_DATASET_SHA256,
        "candidate_a": None, "candidate_b": None, "runtime": None,
        "replay_comparison": None, "original_run_manifest": {"status": "unavailable"},
        "seeds": [], "errors": [],
    }

    def record_error(scope: str, error: Exception) -> None:
        detail = str(error)
        for path, label in (
            (candidate_a, "candidate_a"), (candidate_b, "candidate_b"),
            (archives_root, "archives_root"), (project_root, "project_root"),
        ):
            detail = detail.replace(str(path), label)
        report["errors"].append({"scope": scope, "error": type(error).__name__, "detail": detail})

    try:
        if candidate_a.samefile(candidate_b):
            raise ValueError("two distinct replay files are required")
        report["candidate_a"] = file_identity(candidate_a)
        report["candidate_b"] = file_identity(candidate_b)
        report["candidate_a"]["metadata_sha256"] = sha256(candidate_a.with_suffix(".json"))
        if report["candidate_a"]["metadata_sha256"] != METADATA_SHA256:
            raise ValueError("candidate A paired metadata SHA-256 does not match E4")
        report["replay_comparison"] = compare_replays(candidate_a, candidate_b)
    except (OSError, KeyError, TypeError, ValueError, ImportError) as error:
        record_error("replays", error)
    if report["replay_comparison"] is not None:
        try:
            report["original_run_manifest"] = original_manifest_comparison(archives_root, report["replay_comparison"])
        except (OSError, KeyError, TypeError, ValueError):
            report["original_run_manifest"] = {"status": "unreadable"}

    references = {}
    for seed in ARCHIVE_PINS:
        try:
            references[seed] = load_reference(archives_root, seed)
        except (OSError, KeyError, TypeError, ValueError) as error:
            record_error(f"archive_seed{seed}", error)

    if not report["errors"]:
        try:
            report["runtime"] = validation_runtime()
        except (ImportError, RuntimeError) as error:
            record_error("runtime", error)
    if report["runtime"] is not None:
        for seed, reference in references.items():
            try:
                row = recompute_seed(project_root, candidate_a, seed, reference, report["candidate_a"])
                report["seeds"].append(row)
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, ImportError) as error:
                record_error(f"recompute_seed{seed}", error)
        try:
            for label, path in (("candidate_a", candidate_a), ("candidate_b", candidate_b)):
                if any(report[label][key] != value for key, value in file_identity(path).items()):
                    raise ValueError(f"{label} changed during verification")
            if sha256(candidate_a.with_suffix(".json")) != METADATA_SHA256:
                raise ValueError("candidate A metadata changed during verification")
        except (OSError, ValueError) as error:
            record_error("input_stability", error)

    if report["errors"]:
        report["status"] = UNVERIFIABLE
    elif report["replay_comparison"]["passed"] and all(row["passed"] for row in report["seeds"]):
        report["status"] = EQUIVALENT
    else:
        report["status"] = NOT_EQUIVALENT
    checked_result(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--candidate-a", type=Path, required=True)
    parser.add_argument("--candidate-b", type=Path, required=True)
    parser.add_argument("--archives-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output report already exists")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    report = verify(
        args.project_root.resolve(), args.candidate_a.resolve(), args.candidate_b.resolve(), args.archives_root.resolve(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_receipt(args.output, report)
    print(f"{report['status']}: {args.output}")
    raise SystemExit(int(report["status"] != EQUIVALENT))


if __name__ == "__main__":
    main()
