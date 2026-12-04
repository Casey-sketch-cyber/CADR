"""Materialize the locked Hopper real-network trace replay plan."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from prepare_dm4prime import p2a_reference
from prepare_e2 import (
    EVAL_SEED as ARCHIVE_EVAL_SEED, P2A_EVIDENCE, P2A_EVIDENCE_SHA256, P2A_PLAN, P2A_PLAN_SHA256,
    REFERENCE_METHOD, archived_json, archived_method, canonical_digest, run_descriptor,
)
from prepare_e3 import E2_SELECTION, E2_SELECTION_SHA256, LOCKED_ALPHA, LOCKED_TAU
from prepare_t6 import method_settings, read_index, write_config


ROOT = Path(__file__).resolve().parents[2]
AUDIT = Path("results/revision/E5/trace_distribution.csv")
TRACE_ROOT = Path("data/processed")
TRACE_INDEX = Path("docs/revision/handoff/data_index.csv")
TRACE_INDEX_SHA256 = "c94928a01464362022712f6e219e0b3b9d753630dc3438d2fc9190a848398848"
V1_CONFIG_SHA256 = {
    101: "c4839f0afaa3c239a4561171108f23f649bb07691336f96826c3a13df6df32d0",
    102: "aeff608c85a57d6e684ca9fc9e52318f6fae2edaee0770469f61533a74c954d2",
    103: "2a4b91a0259f48cfcc34fc20855dc59fa2f0bb3395f562c099be668bce026e5b",
    104: "8b5622822af0a926e13657dee3bd008b4758a8fce6e6217f9c665152616585a3",
    105: "66121a939386096b4093a762a7bdd04813ddabb2ae1ef3247a85903e68857b07",
}
SERIES = "ablation_v2_e5_hopper_real_network"
SEEDS = (101, 102, 103, 104, 105)
SCALES = ("native", "x4")
TRACE_IDS = ("wifi_gateway", "wifi_internet", "5g_tmobile", "5g_atnt", "5g_verizon")
SCENARIOS = tuple(f"{trace}_{scale}" for trace in TRACE_IDS for scale in SCALES)
METHODS = ("direct", "full_hazard", REFERENCE_METHOD, "upper_quantile")
EVAL_SEED, EVAL_EPISODES, MAX_DELAY = 52_000_009, 20, 32
CONTROL_PERIOD_MS, ONE_WAY_FACTOR = 50.0, 0.5
PREFLIGHT_SEED, PREFLIGHT_SCENARIO, REPEAT_CASES = 103, "fixed_delay_8", 2


def trace_configs(template: dict) -> list[dict]:
    seen = {scene["name"]: scene for scene in template["scenarios"]}
    selected = [seen[name] for name in SCENARIOS]
    for scene in selected:
        scale = "delay_steps_x1" if scene["name"].endswith("_native") else "delay_steps_x4"
        if scene["type"] != "trace" or scene["delay_column"] != scale:
            raise ValueError(f"unexpected trace replay: {scene['name']}")
    return selected


def trace_pins(project_root: Path, scenarios: list[dict]) -> list[dict]:
    path = project_root / TRACE_INDEX
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != TRACE_INDEX_SHA256:
        raise ValueError("E5 trace pin index differs from the reviewed archive")
    index = read_index(path, "expected_sha256", "expected_bytes")
    pins = []
    for trace in TRACE_IDS:
        native, x4 = (next(item for item in scenarios if item["name"] == f"{trace}_{scale}") for scale in SCALES)
        path = Path(native["path"])
        if path.is_absolute() or ".." in path.parts or x4["path"] != native["path"]:
            raise ValueError(f"inconsistent trace paths for {trace}")
        asset = index[(TRACE_ROOT / path).as_posix()]
        if not asset.get("bytes"):
            raise ValueError(f"missing trace size for {trace}")
        pins.append({"trace_id": trace, "trace_path": path.as_posix(), **asset})
    if len({item["path"] for item in pins}) != len(TRACE_IDS):
        raise ValueError("E5 requires five distinct pinned traces")
    return pins


def reviewed_plan(project_root: Path) -> tuple[dict, dict]:
    selection = archived_json(project_root / E2_SELECTION, E2_SELECTION_SHA256)
    locked = selection["selected"]
    if (locked["tau"], locked["alpha"]) != (LOCKED_TAU, LOCKED_ALPHA):
        raise ValueError("E5 must use the reviewed E2 parameter lock")
    source = archived_json(project_root / P2A_PLAN, P2A_PLAN_SHA256)
    evidence = archived_json(project_root / P2A_EVIDENCE, P2A_EVIDENCE_SHA256)
    if evidence["plan_sha256"] != P2A_PLAN_SHA256 or evidence["verified_episodes"] != 13_200:
        raise ValueError("published E5 hardware evidence differs from P2a")
    batches = {row["training_seed"]: row for row in source["batches"] if row["task"] == "hopper"}
    source_batch = batches[PREFLIGHT_SEED]
    evidence_batch, = (row for row in evidence["batches"] if row["batch_id"] == source_batch["batch_id"])
    p2a_template = archived_json(project_root / source_batch["source_config"], source_batch["source_config_sha256"])
    p2a_config, p2a_run = archived_method(p2a_template, source_batch, REFERENCE_METHOD)
    reference = {
        **p2a_reference(source_batch, p2a_run, p2a_config, evidence_batch),
        "tau": int(p2a_config["posterior_decay_time"]), "alpha": None,
    }
    hardware = dict(p2a_config, scenarios=[scene for scene in p2a_config["scenarios"]
                                           if scene["name"] == PREFLIGHT_SCENARIO])
    if len(hardware["scenarios"]) != 1 or hardware["eval_seed"] != ARCHIVE_EVAL_SEED:
        raise ValueError("missing exact P2a hardware preflight configuration")
    hardware_id = "hopper_seed103_in_order_age_hardware_preflight"
    configs = {hardware_id: hardware}
    hardware_run = run_descriptor(source_batch, hardware, REFERENCE_METHOD, hardware_id)

    runs, repeat, sources = [], [], []
    common_scenarios = None
    for seed in SEEDS:
        source_path = Path(f"configs/generated_formal_v1_hopper_real_network_seed{seed}.json")
        template = archived_json(project_root / source_path, V1_CONFIG_SHA256[seed])
        sources.append({"seed": seed, "config": source_path.as_posix(), "config_sha256": V1_CONFIG_SHA256[seed]})
        scenarios = trace_configs(template)
        if common_scenarios is None:
            common_scenarios = scenarios
        if (
            scenarios != common_scenarios or template["seed"] != seed or template["eval_seed"] != EVAL_SEED
            or template["eval_episodes"] != EVAL_EPISODES or template["max_delay"] != MAX_DELAY
            or template["posterior_decay_time"] != 48.0 or template["ack_lag"] != 1
        ):
            raise ValueError(f"unexpected v1 Hopper trace setup for seed {seed}")
        for method in METHODS:
            base, _ = method_settings(template, "hopper", "full_hazard" if method == "upper_quantile" else method)
            config = dict(base, scenarios=scenarios, experiment_series=SERIES, measure_controller_timing=False)
            alpha = None
            if method == "upper_quantile":
                alpha = LOCKED_ALPHA
                config.update(
                    age_decision_rule=method, aggregation="action_mean", age_quantile=alpha,
                    posterior_decay_time=float(LOCKED_TAU), required_methods=["upper_quantile_a90"],
                )
            run_id = f"hopper_seed{seed}_{method}"
            configs[run_id] = config
            runs.append(run_descriptor(batches[seed], config, method, run_id, alpha))
            if seed == SEEDS[0] and method == REFERENCE_METHOD:
                gate = dict(config, eval_episodes=REPEAT_CASES, scenarios=scenarios[:1])
                for iteration in (1, 2):
                    gate_id = f"{run_id}_trace_preflight_{iteration}"
                    configs[gate_id] = gate
                    repeat.append(run_descriptor(batches[seed], gate, method, gate_id))
    return {
        "schema_version": 1, "stage": "e5", "task": "hopper", "training_seeds": list(SEEDS),
        "p2a_plan_sha256": P2A_PLAN_SHA256, "p2a_evidence_sha256": P2A_EVIDENCE_SHA256,
        "selection": {"tau": LOCKED_TAU, "alpha": LOCKED_ALPHA, "sha256": E2_SELECTION_SHA256,
                      "path": E2_SELECTION.as_posix()},
        "eval_seed": EVAL_SEED, "eval_episodes": EVAL_EPISODES, "scenarios": list(SCENARIOS),
        "audit": AUDIT.as_posix(), "trace_scales": {"native": 1, "x4": 4},
        "control_period_ms": CONTROL_PERIOD_MS, "one_way_factor": ONE_WAY_FACTOR, "max_delay": MAX_DELAY,
        "traces": trace_pins(project_root, common_scenarios), "source_configs": sources,
        "runs": runs, "new_episodes": len(runs) * len(SCENARIOS) * EVAL_EPISODES,
        "hardware_preflight": hardware_run, "hardware_reference": reference,
        "task_preflights": repeat, "hardware_preflight_episodes": EVAL_EPISODES,
        "task_preflight_episodes_each": REPEAT_CASES,
    }, configs


def prepare(project_root: Path, output: Path) -> dict:
    plan, configs = reviewed_plan(project_root)
    for run in [*plan["runs"], plan["hardware_preflight"], *plan["task_preflights"]]:
        write_config(output / run["config"], configs[run["run_id"]])
    write_config(output / "manifest.json", plan)
    return plan


def load_plan(path: Path, project_root: Path = ROOT) -> tuple[dict, str]:
    expected, _ = reviewed_plan(project_root)
    digest = canonical_digest(expected)
    plan = archived_json(path, digest)
    inventory = path.resolve().parent
    for run in [*plan["runs"], plan["hardware_preflight"], *plan["task_preflights"]]:
        config = (inventory / run["config"]).resolve()
        if not config.is_relative_to(inventory):
            raise ValueError(f"E5 config escapes the plan directory: {config}")
        archived_json(config, run["config_sha256"])
    return plan, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output.resolve())
    print(f"Prepared {len(plan['runs'])} E5 formal work units and {plan['new_episodes']} episodes")


if __name__ == "__main__":
    main()
