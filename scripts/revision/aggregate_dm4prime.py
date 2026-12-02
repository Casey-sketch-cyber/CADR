"""Report D-M4′ rollout, reconstruction, policy and state-distribution diagnostics."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import re

import numpy as np
import torch

from aggregate_p2b1 import GPU_FIELDS, RUNTIME_FIELDS, expected_episode_seeds
from aggregate_t6 import load_json, relative_file, validate_plan as validate_p2a_plan, validate_result, write_csv, write_json
from dt_corl_delay.dynamics import DeltaDynamicsEnsemble
from dt_corl_delay.provenance import file_sha256, package_source_provenance, verify_package_source_unchanged
from evaluate_e1_dynamics import DATASET, HORIZON, TRAINING_SEEDS, clean_windows, score_windows, verify_inputs
from prepare_dm4prime import load_plan


TAIL_STEPS = 32
SCOPES = ("full", "early_termination_last32")
METRIC_NAMES = (
    "reconstruction_l2_mean", "reconstruction_l2_p95",
    "policy_action_l2_mean", "policy_action_l2_p95",
    "executed_action_l2_mean", "executed_action_l2_p95",
    "state_z_l2_mean", "state_z_l2_p95", "state_z_abs_max",
)
PREFLIGHT_HASHES = ("manifest_sha256", "preflight_summary_sha256", "reference_summary_sha256")


@dataclass(frozen=True)
class Episode:
    observations: np.ndarray
    actions: np.ndarray
    reconstructed: np.ndarray
    action_deviation: np.ndarray
    executed_action_deviation: np.ndarray
    terminated: bool
    truncated: bool

    @property
    def terminations(self) -> np.ndarray:
        flags = np.zeros(len(self.actions), dtype=bool)
        flags[-1] = self.terminated
        return flags

    @property
    def truncations(self) -> np.ndarray:
        flags = np.zeros(len(self.actions), dtype=bool)
        flags[-1] = self.truncated
        return flags

    def tail(self, steps: int = TAIL_STEPS) -> Episode:
        start = max(0, len(self.actions) - steps)
        return Episode(
            self.observations[start:], self.actions[start:], self.reconstructed[start:],
            self.action_deviation[start:], self.executed_action_deviation[start:], self.terminated, self.truncated,
        )


def trajectory_scopes(episodes: list[Episode], horizon: int) -> dict[str, list[Episode]]:
    return {
        "full": episodes,
        "early_termination_last32": [
            episode.tail() for episode in episodes if episode.terminated and len(episode.actions) < horizon
        ],
    }


def load_trace(path: Path, item: dict, config: dict, summary: dict, mean: np.ndarray,
               std: np.ndarray, action_dim: int) -> tuple[list[Episode], int]:
    with np.load(path, allow_pickle=False) as archive:
        trace = {name: archive[name] for name in archive.files}
    scene, = item["scenarios"]
    method = item["method_id"]
    if (
        trace["training_seed"].shape != () or trace["training_seed"].dtype.kind not in "iu"
        or trace["training_seed"].item() != item["seed"]
        or trace["scenario"].shape != () or trace["scenario"].item() != scene
        or trace["method"].shape != () or trace["method"].item() != method
        or trace["horizon"].shape != () or trace["horizon"].dtype.kind not in "iu"
    ):
        raise ValueError(f"D-M4′ trace identity mismatch for {item['run_id']}")
    horizon = int(trace["horizon"].item())
    expected_seeds = expected_episode_seeds(config)
    result = summary["evaluations"][scene][item["evaluation_key"]]
    length = trace["episode_lengths"]
    if (
        horizon < 1 or length.shape != (len(expected_seeds),) or length.dtype != np.int64
        or np.any(length < 1) or np.any(length > horizon)
        or trace["episode_seeds"].dtype != np.int64
        or trace["episode_seeds"].tolist() != expected_seeds
        or result["episode_seeds"] != expected_seeds
        or result["episode_lengths"] != length.tolist()
        or result["method"] != item["evaluator_method"] or result["scenario"] != scene
        or result["episodes"] != len(expected_seeds)
        or result["privileged_selected_age"] is not (method == "cadr_oracle_age")
    ):
        raise ValueError(f"D-M4′ trace is not paired with its run summary for {item['run_id']}")
    steps = int(length.sum())
    array_specs = {
        "true_states": ((steps + len(length), mean.size), np.float32),
        "executed_actions": ((steps, action_dim), np.float32),
        "reconstructed_normalized_states": ((steps, mean.size), np.float32),
        "policy_action_deviation": ((steps,), np.float64),
        "executed_action_deviation": ((steps,), np.float64),
        "returns": ((len(length),), np.float64),
        "terminated": ((len(length),), np.bool_),
        "truncated": ((len(length),), np.bool_),
        "state_mean": (mean.shape, np.float32),
        "state_std": (std.shape, np.float32),
    }
    for name, (shape, dtype) in array_specs.items():
        array = trace[name]
        if array.shape != shape or array.dtype != dtype or not np.isfinite(array).all():
            raise ValueError(f"invalid D-M4′ {name} array for {item['run_id']}")
    if (
        np.any(trace["policy_action_deviation"] < 0)
        or np.any(trace["executed_action_deviation"] < 0)
        or np.asarray(result["returns"], dtype="<f8").tobytes() != trace["returns"].astype("<f8").tobytes()
        or trace["state_mean"].tobytes() != mean.tobytes() or trace["state_std"].tobytes() != std.tobytes()
    ):
        raise ValueError(f"D-M4′ trace returns, normalization or deviation mismatch for {item['run_id']}")
    if scene == "clean_delay_0" and method == "direct" and (
        np.any(trace["policy_action_deviation"] != 0) or np.any(trace["executed_action_deviation"] != 0)
    ):
        raise ValueError(f"nonzero clean direct action deviation for {item['run_id']}")

    episodes = []
    state_start = action_start = 0
    for index, count in enumerate(length.tolist()):
        state_end, action_end = state_start + count + 1, action_start + count
        episodes.append(Episode(
            trace["true_states"][state_start:state_end], trace["executed_actions"][action_start:action_end],
            trace["reconstructed_normalized_states"][action_start:action_end],
            trace["policy_action_deviation"][action_start:action_end],
            trace["executed_action_deviation"][action_start:action_end],
            bool(trace["terminated"][index]), bool(trace["truncated"][index]),
        ))
        state_start, action_start = state_end, action_end
    return episodes, horizon


def step_samples(episodes: list[Episode], mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if not episodes:
        return np.empty((0, 5), dtype=np.float64)
    states = np.concatenate([episode.observations[:-1] for episode in episodes])
    normalized = ((states - mean) / std).astype(np.float64)
    reconstructed = np.concatenate([episode.reconstructed for episode in episodes])
    deviations = np.concatenate([episode.action_deviation for episode in episodes])
    executed_deviations = np.concatenate([episode.executed_action_deviation for episode in episodes])
    samples = np.column_stack((
        np.linalg.norm(reconstructed - normalized, axis=1), deviations, executed_deviations,
        np.linalg.norm(normalized, axis=1), np.max(np.abs(normalized), axis=1),
    ))
    if not np.isfinite(samples).all():
        raise ValueError("non-finite D-M4′ step metrics")
    return samples


def step_metrics(samples: np.ndarray) -> dict:
    if len(samples) == 0:
        return dict.fromkeys(METRIC_NAMES)
    metrics = [
        value for index in range(4)
        for value in (float(samples[:, index].mean()), float(np.percentile(samples[:, index], 95)))
    ]
    return dict(zip(METRIC_NAMES, (*metrics, float(samples[:, 4].max())), strict=True))


def open_loop(
    episodes: list[Episode], dynamics: DeltaDynamicsEnsemble, mean: torch.Tensor, std: torch.Tensor,
    *, align_terminal: bool = False,
) -> tuple[np.ndarray | None, int]:
    if not any(len(episode.actions) >= HORIZON for episode in episodes):
        return None, 0
    if align_terminal:
        # Complete tail windows end at the actual terminal state. Step metrics
        # still retain every tail decision, including the leading remainder.
        episodes = [
            episode.tail(len(episode.actions) // HORIZON * HORIZON) for episode in episodes
            if len(episode.actions) >= HORIZON
        ]
    observations, actions, scope = clean_windows(episodes)
    return score_windows(dynamics, observations, actions, mean, std), scope["windows"]


def load_e1_curve(project_root: Path, pins: dict, inputs: dict[int, dict]) -> dict[str, np.ndarray]:
    root = project_root.resolve()
    receipt_path = relative_file(root, pins["receipt"])
    receipt_bytes = receipt_path.read_bytes().replace(b"\r\n", b"\n")
    curve_bytes = relative_file(root, pins["csv"]).read_bytes().replace(b"\r\n", b"\n")
    if sha256(receipt_bytes).hexdigest() != pins["receipt_sha256"] or sha256(curve_bytes).hexdigest() != pins["csv_sha256"]:
        raise ValueError("D-M4′ comparison does not match the published E1 curves")
    receipt = json.loads(receipt_bytes)
    expected_inputs = {
        str(seed): {
            role: {key: item[key] for key in ("sha256", "bytes")} for role, item in inputs[seed].items()
        }
        for seed in TRAINING_SEEDS
    }
    if (
        receipt["dataset_id"] != pins["dataset_id"] or receipt["maximum_horizon"] != HORIZON
        or receipt["inputs"] != expected_inputs
        or receipt["outputs"][Path(pins["csv"]).name] != pins["csv_sha256"]
    ):
        raise ValueError("D-M4′ axes or frozen assets differ from the published E1 experiment")
    rows = list(csv.DictReader(io.StringIO(curve_bytes.decode("utf-8"))))
    curves = {}
    for label in (*map(str, TRAINING_SEEDS), "two_seed_mean"):
        points = [row for row in rows if row["training_seed"] == label]
        if [int(row["horizon"]) for row in points] != list(range(1, HORIZON + 1)):
            raise ValueError(f"incomplete E1 comparison horizon for {label}")
        curves[label] = np.array([
            [float(row["ensemble_state_mean_mse"]), float(row["mean_member_mse"])] for row in points
        ]).T
    return curves


def load_models(project_root: Path, inputs: dict[str, dict], seed: int,
                device: torch.device) -> tuple[DeltaDynamicsEnsemble, torch.Tensor, torch.Tensor]:
    policy = torch.load(project_root / inputs["policy"]["path"], map_location="cpu", weights_only=False)
    checkpoint = torch.load(project_root / inputs["dynamics"]["path"], map_location="cpu", weights_only=False)
    config, state = checkpoint["config"], checkpoint["dynamics"]
    if config["seed"] != seed or config["dataset_id"] != DATASET or policy["dataset_metadata"]["dataset_id"] != DATASET:
        raise ValueError(f"D-M4′ frozen Hopper checkpoint metadata mismatch for seed {seed}")
    dynamics = DeltaDynamicsEnsemble(
        state_dim=int(state["state_dim"]), action_dim=int(state["action_dim"]),
        hidden_dims=tuple(config["dynamics_hidden_dims"]), ensemble_size=int(state["ensemble_size"]),
        learning_rate=float(config["dynamics_learning_rate"]), device=device,
    )
    dynamics.load_checkpoint(state)
    dynamics.eval()
    mean, std = policy["state_mean"].reshape(-1), policy["state_std"].reshape(-1)
    if (
        mean.shape != (dynamics.state_dim,) or std.shape != mean.shape
        or mean.dtype != torch.float32 or std.dtype != torch.float32
        or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any()
    ):
        raise ValueError(f"invalid archived medium-v0 normalization for seed {seed}")
    return dynamics, mean, std


def load_p2a_references(plan: dict, reference: Path) -> dict[tuple[int, str, str], dict]:
    """Verify the archived reference files against the published worklist."""
    root = reference.resolve()
    inventory = root / "inventory"
    archived_plan, _ = load_json(inventory / "manifest.json", plan["p2a_plan_sha256"])
    batches = validate_p2a_plan(archived_plan)
    references = {}
    for pin in plan["references"]:
        seed, method, key = pin["seed"], pin["method_id"], pin["evaluation_key"]
        original = batches["hopper", seed]
        source = next(item for item in original["runs"] if item["method_id"] == method)
        config, config_hash = load_json(relative_file(inventory, pin["config"]), pin["config_sha256"])
        batch = relative_file(root / "outputs", pin["batch_id"])
        receipt, receipt_hash = load_json(batch / "batch_receipt.json", pin["receipt_sha256"])
        identity, record = receipt["identity"], receipt["runs"][method]
        summary, summary_hash = load_json(relative_file(batch, record["summary"]), pin["summary_sha256"])
        runtime = {field: summary["runtime"][field] for field in RUNTIME_FIELDS}
        if (
            original["batch_id"] != pin["batch_id"] or original["inputs"] != pin["inputs"]
            or source["config"] != pin["config"] or source["config_sha256"] != config_hash
            or source["evaluation_key"] != key or record["summary_sha256"] != summary_hash
            or receipt.get("schema_version") != 1 or receipt["phase"] != "complete" or record["phase"] != "complete"
            or receipt["inputs"] != pin["inputs"] or receipt["run_plan"] != original["runs"]
            or identity["batch_id"] != pin["batch_id"] or identity["task"] != "hopper"
            or identity["training_seed"] != seed or identity["manifest_sha256"] != plan["p2a_plan_sha256"]
            or identity["source_tree_sha256"] != pin["source_tree_sha256"]
            or summary["local_source_provenance"]["tree_sha256"] != pin["source_tree_sha256"]
            or any(identity["gpu"][field] != pin["gpu"][field] for field in GPU_FIELDS)
            or identity["package_versions"] != pin["package_versions"]
            or runtime["device"] != pin["gpu"]["name"] or runtime["torch"] != pin["package_versions"]["torch"]
            or runtime["dynamics_rollout_dtype"] != "float32"
            or config["seed"] != seed or config["eval_seed"] != plan["eval_seed"]
            or config["eval_episodes"] != plan["eval_episodes"] or config["evaluation_methods"] != [key]
            or config["required_methods"] != [pin["evaluator_method"]] or summary["evaluation_methods"] != [key]
            or summary["deployment_parameter_updates"] is not False
        ):
            raise ValueError(f"invalid P2a D-M4′ reference for seed {seed}, method {method}")
        scene_configs = {scene["name"]: scene for scene in config["scenarios"]}
        episode_seeds = expected_episode_seeds(config)
        for item in plan["runs"]:
            if (item["seed"], item["method_id"]) != (seed, method):
                continue
            scene, = item["scenarios"]
            result = summary["evaluations"][scene][key]
            validate_result("hopper", scene_configs[scene], episode_seeds, pin["evaluator_method"],
                            method == "cadr_oracle_age", result)
            references[seed, scene, method] = {
                "result": result, "config": dict(config, scenarios=[scene_configs[scene]]), "runtime": runtime,
                "config_sha256": config_hash, "summary_sha256": summary_hash, "receipt_sha256": receipt_hash,
            }
    expected = {(item["seed"], item["scenarios"][0], item["method_id"]) for item in plan["runs"]}
    if set(references) != expected:
        raise ValueError("missing archived P2a references for D-M4′")
    return references


def verify_p2a_episode_match(candidate: dict, reference: dict, run_id: str) -> dict:
    expected = reference["result"]
    checks = {
        "episode_seeds_equal": candidate["episode_seeds"] == expected["episode_seeds"],
        "episode_lengths_equal": candidate["episode_lengths"] == expected["episode_lengths"],
        "returns_bitwise_equal": np.asarray(candidate["returns"], dtype="<f8").tobytes()
        == np.asarray(expected["returns"], dtype="<f8").tobytes(),
    }
    if not all(checks.values()):
        fields = ", ".join(field for field, equal in checks.items() if not equal)
        raise ValueError(f"D-M4′ does not match archived P2a episodes for {run_id}: {fields}")
    return {
        "episodes": expected["episodes"], **checks,
        **{f"p2a_{key}": reference[key] for key in ("config_sha256", "summary_sha256", "receipt_sha256")},
    }


def validate_receipt(plan: dict, digest: str, receipt: dict, source: dict) -> dict:
    identity = receipt["identity"]
    reference = plan["references"][0]
    if (
        receipt.get("schema_version") != 1 or receipt["phase"] != "complete"
        or identity["manifest_sha256"] != digest
        or identity["p2a_plan_sha256"] != plan["p2a_plan_sha256"]
        or identity["source_tree_sha256"] != source["tree_sha256"]
        or not re.fullmatch(r"[a-f0-9]{40}", identity["git_commit"])
        or identity["gpu"]["name"] != "Tesla T4"
        or any(not re.fullmatch(r"[a-f0-9]{64}", identity.get("e2_preflight", {}).get(key, ""))
               for key in PREFLIGHT_HASHES)
        or any(identity["gpu"][key] != reference["gpu"][key] for key in GPU_FIELDS)
        or identity["package_versions"] != reference["package_versions"]
        or set(receipt["run_summaries"]) != {item["run_id"] for item in plan["runs"]}
        or sum(row["episodes"] for row in receipt["run_summaries"].values()) != plan["new_episodes"]
    ):
        raise ValueError("D-M4′ receipt differs from the completed reviewed worklist")
    return identity


def collect_run(item: dict, config: dict, output_root: Path, record: dict, identity: dict, reference: dict,
                dynamics: DeltaDynamicsEnsemble, mean: torch.Tensor, std: torch.Tensor) -> dict:
    scene, = item["scenarios"]
    key = item["evaluation_key"]
    root = relative_file(output_root.resolve(), item["run_id"])
    summary, summary_hash = load_json(root / "summary.json", record["summary_sha256"])
    trace = root / "trace.npz"
    trace_hash = file_sha256(trace)
    if (
        trace_hash != record["trace_sha256"] or record["episodes"] != config["eval_episodes"]
        or summary["evaluation_methods"] != [key] or set(summary["evaluations"]) != {scene}
        or set(summary["evaluations"][scene]) - {key, "wall_seconds"}
        or summary["deployment_parameter_updates"] is not False
        or summary["local_source_provenance"]["tree_sha256"] != identity["source_tree_sha256"]
        or config != reference["config"]
        or {key: summary["runtime"][key] for key in RUNTIME_FIELDS} != reference["runtime"]
    ):
        raise ValueError(f"D-M4′ summary or trace provenance mismatch for {item['run_id']}")
    episodes, horizon = load_trace(trace, item, config, summary, mean.numpy(), std.numpy(), dynamics.action_dim)
    bitwise = verify_p2a_episode_match(summary["evaluations"][scene][key], reference, item["run_id"])
    results = {}
    groups = trajectory_scopes(episodes, horizon)
    early_terminations = len(groups["early_termination_last32"])
    for scope, subset in groups.items():
        curve, windows = open_loop(
            subset, dynamics, mean, std, align_terminal=scope == "early_termination_last32",
        )
        results[scope] = {
            "episodes": len(subset), "early_terminated_episodes": early_terminations,
            "samples": step_samples(subset, mean.numpy(), std.numpy()), "curve": curve, "windows": windows,
        }
    return {
        "scope_results": results,
        "evidence": {
            "run_id": item["run_id"], "summary_sha256": summary_hash, "trace_sha256": trace_hash,
            "config_sha256": item["config_sha256"], "episodes": len(episodes), "p2a_bitwise": bitwise,
        },
    }


def build_tables(groups: dict, reference_curves: dict) -> tuple[list[dict], list[dict]]:
    step_rows, curve_rows = [], []
    for (scene, method), results in groups.items():
        for scope in SCOPES:
            per_seed = [results[seed][scope] for seed in TRAINING_SEEDS]
            available = [(seed, row["curve"]) for seed, row in zip(TRAINING_SEEDS, per_seed, strict=True)
                         if row["curve"] is not None]
            baseline = (
                reference_curves["two_seed_mean"] if len(available) == len(TRAINING_SEEDS)
                else reference_curves[str(available[0][0])] if available else None
            )
            pooled = {
                **{key: sum(row[key] for row in per_seed)
                   for key in ("episodes", "early_terminated_episodes", "windows")},
                "samples": np.concatenate([row["samples"] for row in per_seed]),
                "curve": np.mean([curve for _, curve in available], axis=0) if available else None,
            }
            scoped = [
                (str(seed), row, reference_curves[str(seed)], int(row["curve"] is not None))
                for seed, row in zip(TRAINING_SEEDS, per_seed, strict=True)
            ]
            for label, row, e1_curve, n_seed in [*scoped, ("pooled", pooled, baseline, len(available))]:
                common = {"scenario": scene, "method": method, "scope": scope, "training_seed": label}
                step_rows.append({
                    **common, "episodes": row["episodes"], "early_terminated_episodes": row["early_terminated_episodes"],
                    "decision_steps": len(row["samples"]), **step_metrics(row["samples"]),
                })
                for idx in range(HORIZON):
                    state_mse, member_mse = row["curve"][:, idx] if row["curve"] is not None else (None, None)
                    e1_state, e1_member = e1_curve[:, idx] if e1_curve is not None else (None, None)
                    curve_rows.append({
                        **common, "horizon": idx + 1, "windows": row["windows"], "contributing_seeds": n_seed,
                        "ensemble_state_mean_mse": state_mse, "mean_member_mse": member_mse,
                        "e1_medium_v0_ensemble_state_mean_mse": e1_state, "e1_medium_v0_mean_member_mse": e1_member,
                    })
    return step_rows, curve_rows


def report_text(step_rows: list[dict], curve_rows: list[dict]) -> str:
    def value(number: float | None) -> str:
        return f"{number:.5g}" if number is not None else "NA"

    horizon_16 = {
        (row["scenario"], row["scope"]): row for row in curve_rows
        if row["training_seed"] == "pooled" and row["horizon"] == 16
    }
    lines = [
        "# D-M4′ Hopper deployment-state diagnostics", "",
        "The 120 D-M4′ episodes on Tesla T4 match the archived P2a episode seeds, lengths and "
        "raw return bits. Step metrics use the true state before each action and the corresponding oracle "
        "ensemble-mean reconstruction or clean direct input. The reconstructed-state action deviation "
        "compares the frozen policy evaluated at those two states. The executed-action deviation compares "
        "the action sent to the environment with the same true-state policy action.", "",
        "Last-32 results include only episodes with a true termination before the time limit. "
        "Full-episode windows start at reset. Last-32 open-loop windows align at termination to "
        "retain the terminal target, trimming incomplete leading windows. Step metrics retain all tail decisions. "
        "Pooled step summaries concatenate decisions. Pooled curves average contributing seed curves equally. "
        "The pinned E1 medium-v0 curves use the same frozen state normalization and may overlap fitting data.", "",
        "| Scenario | Scope | Early terminations | Steps | Recon L2 mean | Recon-action L2 mean | Executed-action L2 mean | State z L2 p95 | H16 MSE | E1 H16 MSE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in step_rows:
        if row["training_seed"] == "pooled":
            curve = horizon_16[row["scenario"], row["scope"]]
            lines.append(
                f"| {row['scenario']} | {row['scope']} | {row['early_terminated_episodes']} | {row['decision_steps']} "
                f"| {value(row['reconstruction_l2_mean'])} | {value(row['policy_action_l2_mean'])} "
                f"| {value(row['executed_action_l2_mean'])} "
                f"| {value(row['state_z_l2_p95'])} | {value(curve['ensemble_state_mean_mse'])} "
                f"| {value(curve['e1_medium_v0_ensemble_state_mean_mse'])} |"
            )
    lines += [
        "", "Compare delayed and clean online curves alongside the state-deviation and action-deviation rows. "
        "The medium-v0 comparison helps separate deployment difficulty from changes under delay. "
        "A missing curve means the scope had no complete 16-step window.", "",
    ]
    return "\n".join(lines)


def aggregate(
    manifest: Path, outputs: Path, project_root: Path, output: Path, reference: Path, device: str = "cuda",
) -> dict:
    plan, digest = load_plan(manifest, project_root=project_root)
    references = load_p2a_references(plan, reference)
    receipt, receipt_hash = load_json(outputs / "execution_receipt.json")
    source = package_source_provenance()
    identity = validate_receipt(plan, digest, receipt, source)
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_name(target) != identity["gpu"]["name"]:
        raise ValueError("D-M4′ aggregation requires the reviewed Tesla T4 runtime")
    inputs = verify_inputs(project_root)
    e1 = load_e1_curve(project_root, plan["e1_dynamics"], inputs)
    groups, evidence_runs = {}, []
    for seed in TRAINING_SEEDS:
        dynamics, mean, std = load_models(project_root, inputs[seed], seed, target)
        for item in plan["runs"]:
            if item["seed"] != seed:
                continue
            scene, = item["scenarios"]
            config, _ = load_json(relative_file(manifest.resolve().parent, item["config"]), item["config_sha256"])
            completed = collect_run(
                item, config, outputs, receipt["run_summaries"][item["run_id"]], identity,
                references[seed, scene, item["method_id"]], dynamics, mean, std,
            )
            groups.setdefault((scene, item["method_id"]), {})[seed] = completed["scope_results"]
            evidence_runs.append(completed["evidence"])
    verify_package_source_unchanged(source)
    step_rows, curve_rows = build_tables(groups, e1)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "step_metrics.csv", step_rows)
    write_csv(output / "open_loop_mse.csv", curve_rows)
    (output / "report.md").write_text(report_text(step_rows, curve_rows), encoding="utf-8")
    evidence = {
        "schema_version": 1, "stage": "dm4prime", "status": "complete", "verified_episodes": plan["new_episodes"],
        "p2a_bitwise_verified_episodes": sum(run["p2a_bitwise"]["episodes"] for run in evidence_runs),
        "training_seeds": list(TRAINING_SEEDS), "manifest_sha256": digest, "execution_receipt_sha256": receipt_hash,
        "p2a_plan_sha256": plan["p2a_plan_sha256"], "source_tree_sha256": source["tree_sha256"],
        "git_commit": identity["git_commit"],
        "gpu": {key: identity["gpu"][key] for key in GPU_FIELDS},
        "package_versions": identity["package_versions"],
        "e2_preflight": {key: identity["e2_preflight"][key] for key in PREFLIGHT_HASHES},
        "e1_dynamics": {key: plan["e1_dynamics"][key] for key in ("dataset_id", "receipt_sha256", "csv_sha256")},
        "runs": evidence_runs,
        "outputs": {name: file_sha256(output / name) for name in ("step_metrics.csv", "open_loop_mse.csv", "report.md")},
    }
    write_json(output / "manifest.json", evidence)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "outputs", "project-root", "output", "reference"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    receipt = aggregate(args.manifest, args.outputs, args.project_root, args.output, args.reference, args.device)
    print(json.dumps({key: receipt[key] for key in ("stage", "status", "verified_episodes")}))


if __name__ == "__main__":
    main()
