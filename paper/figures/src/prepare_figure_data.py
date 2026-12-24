"""Derive the small tables behind Figures 1, 2, 3 and 5.

Everything else in the data figures is read directly from results/revision.
Without arguments the script rebuilds the tables that need no archived runs.
The archived run summaries are not in the repository, so their directories are
passed on the command line for the other two tables. Intervals reuse the
published bootstrap (10,000 seed-first paired resamples, seed 20261124).

Usage:
  python paper/figures/src/prepare_figure_data.py [--baseline-runs DIR --holdout-runs DIR]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts" / "revision"), str(ROOT / "src")]
from aggregate_t6 import interval, means_and_bootstrap  # noqa: E402
from dt_corl_delay.channel import DelayedObservationChannel  # noqa: E402
from dt_corl_delay.delay_belief import (  # noqa: E402
    CensoredAckDelayEstimator, ContentConditionedAgePosterior,
)
from dt_corl_delay.delay_process import TraceDelay, build_delay_process  # noqa: E402
from dt_corl_delay.upper_quantile import upper_age_quantile  # noqa: E402

RESULTS = ROOT / "results" / "revision"
TABLES = ROOT / "paper" / "figures" / "source_tables"
CONFIG = RESULTS / "E3" / "plan" / "configs" / "hopper_seed103_upper_quantile_tau12_a90.json"
STOCHASTIC = (
    "iid_in_support", "markov_switching", "changepoint_in_support",
    "drifting_to_long_delay", "ood_support_shift", "ood_changepoint",
)
FIXED = ("fixed_delay_4", "fixed_delay_8", "fixed_delay_16")
SELECTION, HOLDOUT = (101, 102), (103, 104, 105)


def write(name: str, rows: list[dict]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summary(samples: np.ndarray) -> dict:
    point, draws = means_and_bootstrap(samples)
    low, high = interval(draws)
    return {"mean": round(float(point), 4), "ci95_low": round(low, 4), "ci95_high": round(high, 4)}


def returns(directory: Path, pattern: str, seed: int, scenarios: tuple[str, ...]) -> np.ndarray:
    """Episode returns, shape (scenario, episode), from exactly one archived summary."""
    matches = [path for path in directory.iterdir() if re.search(pattern.format(seed=seed), path.name)]
    if len(matches) != 1:
        raise ValueError(f"expected one archived run for {pattern} seed {seed}, found {len(matches)}")
    evaluations = json.loads(matches[0].read_text(encoding="utf-8"))["evaluations"]
    rows = []
    for scene in scenarios:
        (key,) = [name for name in evaluations[scene] if name != "wall_seconds"]
        rows.append(evaluations[scene][key]["returns"])
    return np.asarray(rows, dtype=float)


def follow(delay_process, seed: int, tau: float, steps: int):
    """Run the delay channel without a policy; yield (step, packet in use, changed, latest acknowledged packet, posterior)."""
    channel = DelayedObservationChannel(delay_process, random.Random(seed), ack_lag=1)
    channel.reset(np.array([0.0]))
    estimator = CensoredAckDelayEstimator(max_delay=32, ack_lag=1, memory_steps=128, decay_time=tau, prior_strength=2.0)
    estimator.reset()
    posterior = ContentConditionedAgePosterior(32, "hazard")
    posterior.reset(np.array([0.0]))
    latest = 0
    for step_index in range(steps):
        step = channel.advance(step_index)
        acks = step.policy_input.acknowledgements
        generation = step.selected_packet.generated_step
        latest = max([latest, *(int(ack.generated_step) for ack in acks)])
        delay = estimator.update(step_index, acks)
        belief, _, changed = posterior.probabilities(
            np.array([float(generation)]), step_index, acks, estimator.effective_age_probabilities(step_index), delay)
        yield step_index, generation, changed, latest, belief
        channel.send(np.array([float(step_index + 1)]), generated_step=step_index + 1)


def replay(scene: str, episode: int, tau: float):
    """Replay one evaluation scenario; yield (step, true age, oldest feasible age, posterior) on changes.

    Same estimator settings and seeds as scripts/revision/age_error_direction.py, 1,000 steps per episode.
    """
    scenario = {item["name"]: item for item in json.loads(CONFIG.read_text(encoding="utf-8"))["scenarios"]}[scene]
    for step, generation, changed, latest, belief in follow(build_delay_process(scenario), 1001 + 100_003 * episode, tau, 1000):
        if changed:
            yield step, step - generation, min(32, max(0, step - latest - 1)), belief


def age_errors(scene: str) -> dict:
    """Score both age rules on 20 replays, on changed observations from step 200 (tau = 48)."""
    counts = dict.fromkeys(("in_order_hit", "in_order_under", "in_order_over",
                            "posterior_mode_hit", "posterior_mode_under", "posterior_mode_over"), 0)
    changed_steps, episodes = 0, 20
    for episode in range(episodes):
        for step_index, truth, in_order, belief in replay(scene, episode, 48.0):
            if step_index < 200:
                continue
            changed_steps += 1
            for rule, guess in (("in_order", in_order), ("posterior_mode", int(np.argmax(belief)))):
                counts[f"{rule}_{'hit' if guess == truth else 'under' if guess < truth else 'over'}"] += 1
    return {"scenario": scene, "episodes": episodes, "changed_steps": changed_steps,
            **{key: round(value / changed_steps, 6) for key, value in counts.items()}}


def posterior_example() -> None:
    """One age posterior for the framework figure: ten steps after the changepoint of one replay (tau = 12)."""
    scene, episode, step = "ood_changepoint", 1, 260
    truth, in_order, belief = next(rest for index, *rest in replay(scene, episode, 12.0) if index == step)
    write("posterior_example.csv", [
        {"scenario": scene, "episode": episode, "step": step, "age": age, "probability": round(float(value), 6),
         "is_true_age": int(age == truth), "is_quantile_090": int(age == upper_age_quantile(belief, 0.9)),
         "is_in_order_age": int(age == in_order)}
        for age, value in enumerate(belief)
    ])


def timing_example() -> None:
    """Made-up delays for the schematic of the hidden age, run through the same channel and age rules as the experiments."""
    delays = (0, 2, 5, 6, 2, 3, 2)  # packet 0 arrives at reset
    process = TraceDelay(delays[1:], random_start=False)
    rows = []
    for step, generation, changed, latest, belief in follow(process, 0, 12.0, len(delays)):
        feasible = np.flatnonzero(belief)
        rows.append({"step": step, "delay_of_packet_sent": delays[step], "packet_in_use": generation,
                     "observation_changed": int(changed), "latest_acknowledged_packet": latest, "true_age": step - generation,
                     "youngest_feasible_age": int(feasible[0]), "oldest_feasible_age": int(feasible[-1])})
    write("timing_example.csv", rows)


def age_hit_rate() -> None:
    """Share of exact, too-young and too-old ages for the in-order rule and the posterior mode (tau = 48)."""
    with ProcessPoolExecutor(max_workers=6) as pool:
        write("age_hit_rate.csv", list(pool.map(age_errors, STOCHASTIC)))


def offset_curve(baseline_runs: Path) -> None:
    rows = [
        {"scenario": row["scenario"], "offset": int(row["offset"]), "mean": round(float(row["mean"]), 4),
         "ci95_low": round(float(row["ci95_low"]), 4), "ci95_high": round(float(row["ci95_high"]), 4)}
        for row in read(RESULTS / "E1" / "offset_summary" / "absolute.csv")
    ]
    published = {
        row["scenario"]: float(row["mean"])
        for row in read(RESULTS / "E6" / "calibration" / "absolute.csv")
        if row["task"] == "hopper" and row["offset"] == "0"
    }
    for scene in ("fixed_delay_2", "drifting_to_long_delay"):
        samples = np.stack([
            returns(baseline_runs, "hopper_seed{seed}_cadr_oracle_age__", seed, (scene,))[0] for seed in SELECTION
        ])
        row = {"scenario": scene, "offset": 0, **summary(samples)}
        if scene in published and abs(row["mean"] - published[scene]) > 1e-3:
            raise ValueError(f"zero-offset return differs from the calibration run: {row['mean']} {published[scene]}")
        rows.append(row)
    write("age_offset_curve.csv", sorted(rows, key=lambda row: (row["scenario"], row["offset"])))


def forgetting_sweep() -> None:
    rows = []
    text = (RESULTS / "E2" / "discussion" / "estimator_quantile_sweep_seed101_8ep.txt").read_text(encoding="utf-8")
    windows = {"iid_in_support": "stationary", "ood_changepoint": "60 steps after changepoint"}
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] in windows:
            rows.append({
                "scenario": fields[0], "window": windows[fields[0]], "tau": int(fields[1]),
                "changed_steps": int(fields[2]), "posterior_mode_hit": float(fields[3]),
                "bias_steps_alpha_060": float(fields[4].split("/")[1]),
            })
    write("forgetting_sweep.csv", rows)


def ablation_ladder(baseline_runs: Path, holdout_runs: Path) -> None:
    stages = (
        ("Post-Avg(48)", baseline_runs, "hopper_seed{seed}_full_hazard__"),
        ("Post-Avg(12)", holdout_runs, "hopper_seed{seed}_full_hazard_tau12__"),
        ("MAP(12)", holdout_runs, "hopper_seed{seed}_ack_map_hazard_tau12__"),
        ("UQ(12, 0.90)", holdout_runs, "hopper_seed{seed}_upper_quantile_tau12_a90__"),
        ("In-Order", baseline_runs, "hopper_seed{seed}_in_order_age__hopper"),
    )
    published = {
        (row["scenario"], row["method"], row["tau"]): float(row["mean"])
        for row in read(RESULTS / "E3" / "absolute.csv")
    }
    ids = {"Post-Avg(48)": ("full_hazard", "48"), "Post-Avg(12)": ("full_hazard", "12"),
           "MAP(12)": ("ack_map_hazard", "12"), "UQ(12, 0.90)": ("upper_quantile", "12"),
           "In-Order": ("in_order_age", "48")}
    rows = []
    for group, scenarios in (("fixed_4_8_16", FIXED), ("stochastic_six", STOCHASTIC)):
        previous = None
        for name, directory, pattern in stages:
            cube = np.stack([returns(directory, pattern, seed, scenarios) for seed in HOLDOUT])
            for index, scene in enumerate(scenarios):
                if abs(cube[:, index].mean() - published[(scene, *ids[name])]) > 1e-3:
                    raise ValueError(f"archived {name}/{scene} does not reproduce results/revision/E3/absolute.csv")
            pooled = cube.mean(axis=1)
            row = {"group": group, "stage": name, "scenarios": len(scenarios), **summary(pooled)}
            change = summary(pooled - previous) if previous is not None and name != "In-Order" else {}
            row.update({f"delta_{key}": change.get(key, "") for key in ("mean", "ci95_low", "ci95_high")})
            rows.append(row)
            previous = pooled
    write("ablation_pooled.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-runs", type=Path, help="summaries of the five-seed baseline runs")
    parser.add_argument("--holdout-runs", type=Path, help="summaries of the held-out ablation runs")
    arguments = parser.parse_args()
    forgetting_sweep()
    age_hit_rate()
    posterior_example()
    timing_example()
    if arguments.baseline_runs and arguments.holdout_runs:
        offset_curve(arguments.baseline_runs)
        ablation_ladder(arguments.baseline_runs, arguments.holdout_runs)


if __name__ == "__main__":
    main()
