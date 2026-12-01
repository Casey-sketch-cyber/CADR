"""Materialize the reviewed E1 Hopper age-offset plan from pinned P2a inputs."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from aggregate_t6 import load_json, relative_file
from prepare_p2b1 import (
    EVAL_EPISODES,
    METHOD,
    OFFSETS,
    P2A_PLAN,
    P2A_PLAN_SHA256,
    SEEDS,
    archived_json,
    source_config,
)
from prepare_t6 import write_config


ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ("fixed_delay_2", "drifting_to_long_delay")
SERIES = "ablation_v2_e1_hopper"
START = "first_arrival"
NEW_EPISODES = len(SEEDS) * len(OFFSETS) * len(SCENARIOS) * EVAL_EPISODES


def reviewed_plan(project_root: Path) -> tuple[dict, dict[str, dict]]:
    p2a = archived_json(project_root / P2A_PLAN, P2A_PLAN_SHA256)
    batches = {row["training_seed"]: row for row in p2a["batches"] if row["task"] == "hopper"}
    runs, configs = [], {}
    for seed in SEEDS:
        batch = batches[seed]
        baseline = source_config(project_root, batch)
        scenarios = [scene for scene in baseline["scenarios"] if scene["name"] in SCENARIOS]
        if [scene["name"] for scene in scenarios] != list(SCENARIOS):
            raise ValueError(f"reviewed E1 scene definitions are missing or out of order for seed {seed}")
        for offset, label in OFFSETS:
            run_id = f"hopper_seed{seed}_offset_{label}"
            config = dict(
                baseline, scenarios=scenarios, experiment_series=SERIES, include_cadr_oracle_age=False,
                evaluation_methods=[METHOD], required_methods=[METHOD], oracle_age_offset=offset,
                oracle_age_offset_start=START,
            )
            content = json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            runs.append({
                "run_id": run_id, "seed": seed, "offset": offset, "config": f"configs/{run_id}.json",
                "config_sha256": sha256(content.encode("utf-8")).hexdigest(),
                "scenarios": list(SCENARIOS), "inputs": batch["inputs"],
            })
            configs[run_id] = config
    plan = {
        "schema_version": 1, "stage": "e1", "p2a_plan_sha256": P2A_PLAN_SHA256,
        "scenarios": list(SCENARIOS), "eval_episodes": EVAL_EPISODES,
        "new_episodes": NEW_EPISODES, "runs": runs,
    }
    return plan, configs


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    for run in plan["runs"]:
        write_config(output / run["config"], configs[run["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(path: Path, project_root: Path = ROOT) -> tuple[dict, str]:
    plan, digest = load_json(path)
    expected, _ = reviewed_plan(project_root)
    if plan != expected:
        raise ValueError("E1 manifest differs from the reviewed plan")
    inventory = path.resolve().parent
    for run in plan["runs"]:
        load_json(relative_file(inventory, run["config"]), run["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(json.dumps({key: plan[key] for key in ("stage", "new_episodes")}))


if __name__ == "__main__":
    main()
