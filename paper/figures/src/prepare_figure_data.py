"""Derive the tables in source_tables/ behind the figures, Table 1 and the percentages in the text.

Without arguments the script rebuilds the tables that need no archived runs. The per-episode run summaries are not in
the repository. For the other tables, unpack the archives into one folder each and pass their parent directory:

  p2a  five-policy Hopper baselines      e4   Walker2d and HalfCheetah       sc   StackCube
  e1   Hopper with a wrong age           e5   recorded 5G and WiFi delays    sch  StackCube, second evaluation
  e3   Hopper policies 103-105           e6   second evaluation              e6c  one-step age errors

Every mean is compared with the published tables in results/revision before anything is written. Intervals reuse the
published bootstrap (10,000 paired resamples, policies first and episodes second, seed 20261124).

The recorded network delays are not in the repository either. Pass the folder that holds wifi/ and 5g/ to rebuild
network_ages.csv.

Usage:
  python paper/figures/src/prepare_figure_data.py [--archives DIR] [--traces DIR]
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
NETWORK_CONFIG = RESULTS / "E5" / "plan" / "configs" / "hopper_seed103_upper_quantile.json"
STOCHASTIC = (
    "iid_in_support", "markov_switching", "changepoint_in_support",
    "drifting_to_long_delay", "ood_support_shift", "ood_changepoint",
)
PRIORITY = ("markov_switching", "drifting_to_long_delay", "ood_support_shift", "ood_changepoint")
STACK = ("markov_switching", "ood_changepoint", "ood_drifting")
LEANS = (0.6, 0.75, 0.9, 1.0)
TRACES = ("wifi_gateway", "wifi_internet", "5g_tmobile", "5g_atnt", "5g_verizon")
TUNING, HOLDOUT, ALL = (101, 102), (103, 104, 105), (101, 102, 103, 104, 105)
FULL_EPISODE = 1000  # control steps; a legged robot that reaches them has not fallen

# Method names in the paper. "averaging" keeps its original memory length, which on Hopper serves it best over all delay patterns.
P2A = {"none": "_direct__hopper", "averaging": "_full_hazard__hopper", "oldest": "_in_order_age__hopper", "true": "_cadr_oracle_age__hopper"}
E3 = {"averaging_short": "_full_hazard_tau12/", "likely": "_ack_map_hazard_tau12/", "old_side": "_upper_quantile_tau12_a90/"}
E4 = {"none": "_direct_delayed/", "averaging": "_full_hazard/", "oldest": "_in_order_age/", "old_side": "_upper_quantile_delayed/", "true": "_cadr_oracle_age/"}
E5 = {"none": "_direct/", "averaging": "_full_hazard/", "oldest": "_in_order_age/", "old_side": "_upper_quantile/"}
# "computed" is our rule with the lean that follows from the measured costs instead of 0.9.
E6 = {"averaging": "_full_hazard_48/", "averaging_short": "_full_hazard_12/", "oldest": "_in_order_age/",
      "computed": "_upper_quantile_calibrated_delayed/", "old_side": "_upper_quantile_090/"}
SCH = {"averaging": "_full_hazard_24_delayed/", "averaging_short": "_full_hazard_12_delayed/", "oldest": "_in_order_age_delayed/",
       "computed": "_upper_quantile_calibrated_delayed/", "old_side": "_upper_quantile_090_delayed/"}


def runs(archive: str, robot: str, names: dict) -> dict:
    return {method: (archive, f"/{robot}_seed{{seed}}{suffix}") for method, suffix in names.items()}


# block: robot, policies (training seeds), delay patterns, run folder of each method
HOPPER = {method: ("p2a", f"hopper_seed{{seed}}{suffix}") for method, suffix in P2A.items()}
# The most likely age with the memory of Fig. 3a. The runs of the two tuning policies are in one archive, the others in another.
LIKELY_LONG = {"likely_long": (("p2a", "hopper_seed{seed}_ack_map_hazard__hopper"), ("e3", "/hopper_seed{seed}_ack_map_hazard_tau48/"))}
BLOCKS = {
    "hopper": ("hopper", HOLDOUT, STOCHASTIC, {**HOPPER, **runs("e3", "hopper", E3)}),
    "hopper_all_policies": ("hopper", ALL, STOCHASTIC, {**HOPPER, **LIKELY_LONG}),
    "walker2d": ("walker2d", ALL, STOCHASTIC, runs("e4", "walker2d", E4)),
    "stackcube": ("stackcube", ALL, STACK, runs("sc", "stackcube", E4)),
    "networks_recorded": ("hopper", ALL, tuple(f"{trace}_native" for trace in TRACES), runs("e5", "hopper", E5)),
    "networks_x4": ("hopper", ALL, tuple(f"{trace}_x4" for trace in TRACES), runs("e5", "hopper", E5)),
    "networks_recorded_holdout": ("hopper", HOLDOUT, tuple(f"{trace}_native" for trace in TRACES), runs("e5", "hopper", E5)),
    "networks_x4_holdout": ("hopper", HOLDOUT, tuple(f"{trace}_x4" for trace in TRACES), runs("e5", "hopper", E5)),
    "second_hopper": ("hopper", HOLDOUT, PRIORITY, runs("e6", "hopper", E6)),
    "second_walker2d": ("walker2d", HOLDOUT, PRIORITY, runs("e6", "walker2d", E6)),
    "second_stackcube": ("stackcube", HOLDOUT, STACK, runs("sch", "stackcube", SCH)),
}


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


def summary(samples: np.ndarray, reference: np.ndarray | None = None) -> dict:
    """Mean and interval, as a percentage of a paired reference if one is given. Equal shapes draw equal resamples."""
    point, draws = means_and_bootstrap(samples)
    if reference is not None:
        whole, whole_draws = means_and_bootstrap(reference)
        point, draws = 100 * point / whole, 100 * draws / whole_draws
    low, high = interval(draws)
    return {"mean": round(float(point), 4), "ci95_low": round(low, 4), "ci95_high": round(high, 4)}


class Archives:
    """Per-episode results of the archived runs. A run is found by the name of its folder."""

    def __init__(self, directory: Path) -> None:
        self.files = {folder.name: {path.as_posix(): path for path in folder.rglob("summary.json")}
                      for folder in directory.iterdir() if folder.is_dir()}

    def episodes(self, source: tuple, seeds, scenarios, fields) -> list[np.ndarray]:
        """One array (policy, scenario, episode) for each field. `source` is one (archive, folder) pair or several to look in."""
        places = [source] if isinstance(source[0], str) else source
        values = {field: [] for field in fields}
        for seed in seeds:
            matches = [path for archive, pattern in places for name, path in self.files[archive].items()
                       if re.search(pattern.format(seed=seed), name)]
            if len(matches) != 1:
                raise ValueError(f"expected one run for {places} seed {seed}, found {len(matches)}")
            evaluations = json.loads(matches[0].read_text(encoding="utf-8"))["evaluations"]
            for field in fields:
                rows = []
                for scenario in scenarios:
                    (key,) = [name for name in evaluations[scenario] if name != "wall_seconds"]
                    rows.append(evaluations[scenario][key][field])
                values[field].append(rows)
        return [np.asarray(values[field], dtype=float) for field in fields]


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


def network_age_shares(scenario: dict) -> dict:
    """Replay one recorded network 12 times and compare the age chosen by our rule with the oldest possible age."""
    seed = json.loads(NETWORK_CONFIG.read_text(encoding="utf-8"))["eval_seed"]
    counts, replays = dict.fromkeys(("new_observations", "oldest_exact", "old_side_exact", "old_side_too_new", "same_choice"), 0), 12
    for episode in range(replays):
        for step, generation, changed, latest, belief in follow(build_delay_process(scenario), seed + 100_003 * episode, 12.0, 1000):
            if not changed:
                continue
            truth, oldest, chosen = step - generation, min(32, max(0, step - latest - 1)), upper_age_quantile(belief, 0.9)
            for key, value in (("new_observations", True), ("oldest_exact", oldest == truth), ("old_side_exact", chosen == truth),
                               ("old_side_too_new", chosen < truth), ("same_choice", chosen == oldest)):
                counts[key] += bool(value)
    total = counts.pop("new_observations")
    return {"delay_pattern": scenario["name"], "replays": replays, "new_observations": total,
            **{key: round(value / total, 6) for key, value in counts.items()}}


def network_ages(traces: Path) -> None:
    """How often the oldest possible age is the true one on the recorded networks (tau = 12, alpha = 0.90)."""
    scenarios = [{**item, "path": str(traces / item["path"])}
                 for item in json.loads(NETWORK_CONFIG.read_text(encoding="utf-8"))["scenarios"]]
    with ProcessPoolExecutor(max_workers=6) as pool:
        write("network_ages.csv", list(pool.map(network_age_shares, scenarios)))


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


def lean_errors(case: tuple[str, float]) -> list[list[float]]:
    """Shares of exact, too new and too old ages for every lean, on the replays and steps that age_errors scores."""
    scene, tau = case
    counts = np.zeros((len(LEANS), 3))
    for episode in range(20):
        for step_index, truth, _, belief in replay(scene, episode, tau):
            if step_index >= 200:
                for index, alpha in enumerate(LEANS):
                    chosen = upper_age_quantile(belief, alpha)
                    counts[index, 0 if chosen == truth else 1 if chosen < truth else 2] += 1
    return (counts / counts.sum(axis=1, keepdims=True)).tolist()


def lean_sweep() -> None:
    """Return and accuracy of the chosen age for every setting of the rule, averaged over the six delay patterns.

    The returns are published and come from the two policies used for tuning. The ages need only the delays.
    """
    published: dict = {}
    for row in read(RESULTS / "E2" / "absolute.csv"):
        if row["method_id"] in ("upper_quantile", "in_order_age") and row["scenario"] in STOCHASTIC:
            published.setdefault((row["tau"], row["alpha"]), []).append(float(row["mean"]))
    oldest = published.pop(("", ""))
    settings = {**published, **{(tau, "1.0"): oldest for tau in ("8", "12", "48")}}  # alpha = 1 never uses the estimate
    memories = ("8", "12", "48")
    with ProcessPoolExecutor(max_workers=8) as pool:
        shares = list(pool.map(lean_errors, [(scene, float(tau)) for tau in memories for scene in STOCHASTIC]))
    accuracy = np.reshape(shares, (len(memories), len(STOCHASTIC), len(LEANS), 3)).mean(axis=1)
    rows = []
    for (tau, alpha), means in sorted(settings.items(), key=lambda item: (int(item[0][0]), float(item[0][1]))):
        if len(means) != len(STOCHASTIC):
            raise ValueError(f"{len(means)} delay patterns for tau {tau}, alpha {alpha}")
        exact, too_new, too_old = 100 * accuracy[memories.index(tau), LEANS.index(float(alpha))]
        rows.append({"memory_tau": tau, "alpha": alpha, "mean": round(sum(means) / len(means), 4),
                     "exact_percent": round(exact, 4), "too_new_percent": round(too_new, 4), "too_old_percent": round(too_old, 4)})
    write("lean_sweep.csv", rows)


def published_means() -> dict:
    """(block, delay pattern, method) -> mean in results/revision, wherever the same runs were published."""
    names = {"direct": "none", "full_hazard": "averaging", "in_order_age": "oldest", "upper_quantile": "old_side", "cadr_oracle_age": "true"}
    found = {}
    for row in read(RESULTS / "E3" / "absolute.csv"):
        method = {("full_hazard", "12"): "averaging_short", ("ack_map_hazard", "12"): "likely"}.get((row["method"], row["tau"]), names.get(row["method"]))
        found["hopper", row["scenario"], method] = float(row["mean"])
    for row in read(RESULTS / "E3" / "five_seed_summary.csv"):
        if (row["method"], row["tau"]) == ("ack_map_hazard", "48"):
            found["hopper_all_policies", row["scenario"], "likely_long"] = float(row["mean"])
    for row in read(RESULTS / "T6" / "absolute_hopper.csv"):
        if row["seed_count"] == "5" and row["endpoint"] == "raw_return" and row["method"] in names:
            found["hopper_all_policies", row["scenario"], names[row["method"]]] = float(row["score"])
    for row in read(RESULTS / "E4" / "absolute.csv"):
        if row["endpoint"] == "mean_return" and row["method"] in names:
            found[row["task"], row["scenario"], names[row["method"]]] = float(row["mean"])
    for row in read(RESULTS / "StackCube_v2" / "main" / "absolute.csv"):
        if row["endpoint"] == "mean_success_occupancy" and row["method"] in names:
            found["stackcube", row["scenario"], names[row["method"]]] = float(row["mean"])
    for row in read(RESULTS / "E5" / "absolute.csv"):
        block = "networks_recorded" if row["scale"] == "native" else "networks_x4"
        found[block, row["scenario"], names[row["method"]]] = float(row["mean_raw_return"])
    second = {"full_hazard_12": "averaging_short", "full_hazard_24": "averaging", "full_hazard_48": "averaging",
              "in_order_age": "oldest", "upper_quantile_090": "old_side", "upper_quantile_calibrated": "computed"}
    for path in (RESULTS / "E6" / "holdout" / "absolute.csv", RESULTS / "StackCube_v2" / "e6" / "holdout" / "absolute.csv"):
        for row in read(path):
            task = "stackcube" if "StackCube_v2" in path.parts else row["task"]
            if row["method"] in second and row["endpoint"] in ("mean_return", "mean_success_occupancy"):
                if not (task != "stackcube" and row["method"] == "full_hazard_24"):
                    found[f"second_{task}", row["scenario"], second[row["method"]]] = float(row["mean"])
    return found


def results_and_gains(archives: Path) -> None:
    """Performance of every rule by delay pattern and on average, and the paired gain of our rule over the others."""
    archive, published, results, gains, compared = Archives(archives), published_means(), [], [], 0
    for block, (robot, seeds, patterns, sources) in BLOCKS.items():
        score, finished = {}, {}
        for method, source in sources.items():
            if robot == "stackcube":
                (share,) = archive.episodes(source, seeds, patterns, ("success_occupancies",))
                score[method] = 100 * share
            else:
                score[method], lengths = archive.episodes(source, seeds, patterns, ("returns", "episode_lengths"))
                finished[method] = 100.0 * (lengths >= FULL_EPISODE)
            for index, pattern in enumerate((*patterns, "average")):
                values = score[method].mean(axis=1) if pattern == "average" else score[method][:, index]
                known = published.get((block, pattern, method))
                if known is not None:
                    compared += 1
                    if abs(values.mean() - known) > 1e-3:
                        raise ValueError(f"{block}/{pattern}/{method}: archive {values.mean()}, published {known}")
                row = {"block": block, "delay_pattern": pattern, "method": method, "policies": len(seeds),
                       "episodes_per_policy": values.shape[1], **summary(values)}
                falls = finished.get(method)
                falls = None if falls is None else summary(falls.mean(axis=1) if pattern == "average" else falls[:, index])
                results.append({**row, **{f"finished_{key}": falls[key] if falls else "" for key in ("mean", "ci95_low", "ci95_high")},
                                "share_of_true_mean": "", "share_of_true_ci95_low": "", "share_of_true_ci95_high": ""})
                if pattern == "average" and "true" in sources:
                    exact = archive.episodes(sources["true"], seeds, patterns, ("success_occupancies" if robot == "stackcube" else "returns",))[0]
                    share = summary(values, exact.mean(axis=1) * (100 if robot == "stackcube" else 1))
                    results[-1].update({f"share_of_true_{key}": value for key, value in share.items()})
        ours = "old_side" if "old_side" in score else "oldest"
        for method in score:
            if method in (ours, "true"):
                continue
            pooled = {name: values.mean(axis=1) for name, values in score.items()}
            row = {"block": block, "method": ours, "baseline": method, **summary(pooled[ours] - pooled[method]),
                   "relative_percent": round(100 * (pooled[ours].mean() / pooled[method].mean() - 1), 4)}
            falls = summary(finished[ours].mean(axis=1) - finished[method].mean(axis=1)) if finished else None
            gains.append({**row, **{f"finished_{key}": falls[key] if falls else "" for key in ("mean", "ci95_low", "ci95_high")}})
    print(f"{compared} means agree with results/revision")
    write("results_by_pattern.csv", results)
    write("gains.csv", gains)


def age_error_cost(archives: Path) -> None:
    """Runs with an age that is wrong by a fixed number of steps, averaged over two delay patterns per robot (tuning policies)."""
    archive = Archives(archives)
    cases = {
        "hopper": (("fixed_delay_2", "drifting_to_long_delay"), {
            -2: ("e1", "/hopper_seed{seed}_offset_m2/"), -1: ("e1", "/hopper_seed{seed}_offset_m1/"), 0: HOPPER["true"],
            1: ("e1", "/hopper_seed{seed}_offset_p1/"), 2: ("e1", "/hopper_seed{seed}_offset_p2/")}),
        "walker2d": (("fixed_delay_2", "fixed_delay_4"), {
            -1: ("e6c", "/walker2d_seed{seed}_offset_neg1/"), 0: ("e6c", "/walker2d_seed{seed}_offset_zero/"),
            1: ("e6c", "/walker2d_seed{seed}_offset_pos1/")}),
    }
    published = {("hopper", row["scenario"], int(row["offset"])): float(row["mean"]) for row in read(RESULTS / "E1" / "offset_summary" / "absolute.csv")}
    published.update({("walker2d", row["scenario"], int(row["offset"])): float(row["mean"])
                      for row in read(RESULTS / "E6" / "calibration" / "absolute.csv") if row["task"] == "walker2d"})
    rows = []
    for robot, (patterns, sources) in cases.items():
        runs_at = {offset: archive.episodes(source, TUNING, patterns, ("returns", "episode_lengths")) for offset, source in sources.items()}
        exact = runs_at[0][0].mean()
        for offset, (sample, lengths) in runs_at.items():
            for index, pattern in enumerate(patterns):
                known = published.get((robot, pattern, offset))
                if known is not None and abs(sample[:, index].mean() - known) > 1e-3:
                    raise ValueError(f"{robot}/{pattern}/{offset}: archive {sample[:, index].mean()}, published {known}")
            result, finished = summary(sample.mean(axis=1)), summary(100.0 * (lengths >= FULL_EPISODE).mean(axis=1))
            rows.append({"robot": robot, "delay_patterns": "|".join(patterns), "age_error_steps": offset, **result,
                         "percent_of_exact": round(100 * result["mean"] / exact, 4),
                         **{f"finished_{key}": value for key, value in finished.items()}})
    write("age_error_cost.csv", rows)


def computed_lean(archives: Path) -> None:
    """The lean that follows from the measured costs, and the gain over averaging with it and with 0.9 (second evaluation)."""
    archive, costs = Archives(archives), {}
    calibration = json.loads((RESULTS / "E6" / "calibration" / "calibration.json").read_text(encoding="utf-8"))["tasks"]
    for robot in ("hopper", "walker2d"):
        task = calibration[robot]
        exact = np.mean([scene["returns_by_offset"]["0"] for scene in task["scenarios"].values()])
        costs[robot] = exact, task["mean_under_cost"], task["mean_over_cost"], task["alpha"]
    arm = json.loads((RESULTS / "StackCube_v2" / "e6" / "calibration" / "calibration.json").read_text(encoding="utf-8"))
    exact = np.mean([scene["occupancy_by_offset_pp"]["0"] for scene in arm["scenes"].values()])
    costs["stackcube"] = exact, arm["mean_under_cost_pp"], arm["mean_over_cost_pp"], arm["alpha"]
    rows = []
    for robot, (exact, too_new, too_old, lean) in costs.items():
        _, seeds, patterns, sources = BLOCKS[f"second_{robot}"]
        field = "success_occupancies" if robot == "stackcube" else "returns"
        score = {rule: archive.episodes(sources[rule], seeds, patterns, (field,))[0].mean(axis=1) for rule in ("averaging", "computed", "old_side")}
        row = {"robot": robot, "performance_with_exact_age": round(float(exact), 4), "cost_too_new_percent": round(100 * too_new / exact, 4),
               "cost_too_old_percent": round(100 * too_old / exact, 4), "computed_lean": lean}
        for rule in ("computed", "old_side"):
            row.update({f"{rule}_gain_percent_{key}": round(value - 100, 4) for key, value in summary(score[rule], score["averaging"]).items()})
        rows.append(row)
    write("computed_lean.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archives", type=Path, help="parent directory of the unpacked run archives")
    parser.add_argument("--traces", type=Path, help="directory of the recorded network delays")
    arguments = parser.parse_args()
    forgetting_sweep()
    lean_sweep()
    age_hit_rate()
    posterior_example()
    timing_example()
    if arguments.archives:
        results_and_gains(arguments.archives)
        age_error_cost(arguments.archives)
        computed_lean(arguments.archives)
    if arguments.traces:
        network_ages(arguments.traces)


if __name__ == "__main__":
    main()
