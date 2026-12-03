"""Aggregate the reviewed Hopper E3 design from verified, episode-paired returns."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from aggregate_t6 import BOOTSTRAP_SEED, EPISODES, RESAMPLES, interval, means_and_bootstrap, write_csv, write_json
from prepare_e3 import DECISION_SCENARIOS, H3_SCENARIOS, HOLDOUT_SEEDS, SCENARIOS, SELECTION_SEEDS


ROOT = Path(__file__).resolve().parents[2]
FULL48 = ("full_hazard", 48, None)
MAP48 = ("ack_map_hazard", 48, None)
BASELINE_IDS = ("direct", "full_legacy", "in_order_age", "cadr_oracle_age")
FIVE_SEEDS = (*SELECTION_SEEDS, *HOLDOUT_SEEDS)
HARM_MARGIN = -100.0
Method = tuple[str, int, float | None]
Scores = dict[tuple[int, Method, str], np.ndarray]


def method_fields(method: Method, prefix: str = "") -> dict:
    return dict(zip(
        (f"{prefix}method", f"{prefix}tau", f"{prefix}alpha"), method, strict=True
    ))


def seed_fields(seeds: tuple[int, ...]) -> dict:
    return {
        "training_seeds": "|".join(map(str, seeds)),
        "selection_seeds": "|".join(str(seed) for seed in seeds if seed in SELECTION_SEEDS),
        "seed_count": len(seeds),
        "episodes_per_seed": EPISODES,
    }


def score_matrix(scores: Scores, seeds: tuple[int, ...], method: Method, scene: str) -> np.ndarray:
    values = np.stack([scores[seed, method, scene] for seed in seeds])
    if values.shape != (len(seeds), EPISODES) or not np.isfinite(values).all():
        raise ValueError(f"expected {EPISODES} finite paired episode returns per seed for {method}/{scene}")
    return values


def summarize(samples: np.ndarray) -> dict:
    point, draws = means_and_bootstrap(samples)
    low, high = interval(draws)
    return {"mean": float(point), "ci95_low": low, "ci95_high": high}


def paired_row(scores: Scores, seeds: tuple[int, ...], method: Method, baseline: Method,
               scene: str, hypothesis: str = "") -> dict:
    difference = score_matrix(scores, seeds, method, scene) - score_matrix(scores, seeds, baseline, scene)
    hypothesis_scenes = H3_SCENARIOS if hypothesis == "H3" else DECISION_SCENARIOS
    return {
        "scenario": scene,
        "hypothesis": hypothesis,
        "priority_scene": bool(hypothesis) and scene in hypothesis_scenes,
        **method_fields(method),
        **method_fields(baseline, "baseline_"),
        **seed_fields(seeds),
        **summarize(difference),
        **{f"seed_{seed}_mean": float(row.mean()) for seed, row in zip(seeds, difference, strict=True)},
    }


def assess_decision(rows: list[dict]) -> dict:
    intervals = {}
    for row in rows:
        if row["hypothesis"]:
            key = (row["hypothesis"], row["scenario"])
            if key in intervals:
                raise ValueError(f"duplicate E3 hypothesis result {key}")
            intervals[key] = row["ci95_low"], row["ci95_high"]
    expected = {(hypothesis, scene) for hypothesis in ("H1", "H2", "H3") for scene in SCENARIOS}
    if intervals.keys() != expected:
        raise ValueError("E3 decisions require all 12 scenes for each of H1, H2 and H3")

    def positive(hypothesis: str, scenes: tuple[str, ...]) -> list[str]:
        return [scene for scene in scenes if intervals[hypothesis, scene][0] > 0]

    h1_positive = positive("H1", DECISION_SCENARIOS)
    harm_scenes = [scene for scene in SCENARIOS if intervals["H1", scene][1] < HARM_MARGIN]
    h2_positive = positive("H2", DECISION_SCENARIOS)
    h3_positive = positive("H3", H3_SCENARIOS)
    h1_pass = len(h1_positive) >= 2 and not harm_scenes
    h2_pass = len(h2_positive) >= 3
    if h1_pass:
        branch = "confirmatory_support_vs_in_order"
    elif h2_pass:
        branch = "secondary_support_vs_full48_only"
    else:
        branch = "strong_baselines_and_mechanisms"
    return {
        "H1": {
            "role": "confirmatory",
            "passed": h1_pass,
            "training_seeds": HOLDOUT_SEEDS,
            "family_level": 0.05,
            "rule": "Rüger four-take-two with one-sided level 0.025 and a harm check across all 12 scenarios",
            "priority_scenes": DECISION_SCENARIOS,
            "positive_priority_scenes": h1_positive,
            "required_positive_count": 2,
            "harm_margin": HARM_MARGIN,
            "harm_scenes": harm_scenes,
        },
        "H2": {
            "role": "prespecified_secondary",
            "passed": h2_pass,
            "training_seeds": HOLDOUT_SEEDS,
            "level": 0.05,
            "priority_scenes": DECISION_SCENARIOS,
            "positive_priority_scenes": h2_positive,
            "required_positive_count": 3,
        },
        "H3": {
            "role": "prespecified_secondary",
            "passed": len(h3_positive) == len(H3_SCENARIOS),
            "training_seeds": FIVE_SEEDS,
            "selection_seeds": SELECTION_SEEDS,
            "level": 0.05,
            "priority_scenes": H3_SCENARIOS,
            "positive_priority_scenes": h3_positive,
            "required_positive_count": len(H3_SCENARIOS),
        },
        "interpretation_branch": branch,
    }


def build_tables(plan: dict, scores: Scores) -> tuple[dict, dict]:
    tau, alpha = plan["selection"]["tau"], plan["selection"]["alpha"]
    uq = ("upper_quantile", tau, alpha)
    full, ack_map = ("full_hazard", tau, None), ("ack_map_hazard", tau, None)
    stages = (FULL48, full, ack_map, uq)

    baseline_methods = {}
    for method_id in BASELINE_IDS:
        matches = {method for _, method, _ in scores if method[0] == method_id}
        if len(matches) != 1:
            raise ValueError(f"expected exactly one verified E3 identity for {method_id}")
        baseline_methods[method_id], = matches
    in_order = baseline_methods["in_order_age"]
    methods = (*baseline_methods.values(), FULL48, MAP48, full, ack_map, uq)

    tables = {"absolute": [], "paired": [], "decomposition": [], "five_seed_summary": []}
    for scene in SCENARIOS:
        five_seed_baseline = score_matrix(scores, FIVE_SEEDS, in_order, scene)
        for method in methods:
            common = {"scenario": scene, **method_fields(method)}
            heldout = score_matrix(scores, HOLDOUT_SEEDS, method, scene)
            tables["absolute"].append({**common, **seed_fields(HOLDOUT_SEEDS), **summarize(heldout)})
            five_seed = score_matrix(scores, FIVE_SEEDS, method, scene)
            combined_delta = summarize(five_seed - five_seed_baseline)
            tables["five_seed_summary"].append({
                **common,
                **seed_fields(FIVE_SEEDS),
                "scope": "descriptive_includes_selection_seeds",
                **summarize(five_seed),
                **{f"delta_vs_in_order_{key}": value for key, value in combined_delta.items()},
            })
            if method != uq:
                hypothesis = "H1" if method == in_order else "H2" if method == FULL48 else ""
                tables["paired"].append(
                    paired_row(scores, HOLDOUT_SEEDS, uq, method, scene, hypothesis)
                )
        tables["paired"].append(paired_row(scores, FIVE_SEEDS, MAP48, FULL48, scene, "H3"))

        previous = None
        for step, method in enumerate(stages, start=1):
            row = {
                "scenario": scene,
                "stage": step,
                **method_fields(method),
                **seed_fields(HOLDOUT_SEEDS),
                **summarize(score_matrix(scores, HOLDOUT_SEEDS, method, scene)),
            }
            if previous is not None:
                delta = score_matrix(scores, HOLDOUT_SEEDS, method, scene) - score_matrix(
                    scores, HOLDOUT_SEEDS, previous, scene
                )
                row.update(method_fields(previous, "previous_"))
                row.update({f"delta_{key}": value for key, value in summarize(delta).items()})
            tables["decomposition"].append(row)
            previous = method
    return tables, assess_decision(tables["paired"])


def report_text(plan: dict, decision: dict) -> str:
    selection = plan["selection"]
    lines = [
        "# E3 Hopper held-out evaluation", "",
        f"E2 locked the upper-quantile method at τ = {selection['tau']} and α = {selection['alpha']:.2f}.",
        "H1 and H2 use held-out training seeds 103–105. Prespecified H3 combines five seeds.",
        "Training seeds 101 and 102 were used to select the upper-quantile parameters.", "",
        f"The estimates use raw Hopper return and {EPISODES} episode pairs per seed and scenario.",
        f"The 95% percentile intervals use {RESAMPLES:,} seed-first resamples with seed {BOOTSTRAP_SEED}.",
        "All 12 scenarios are reported, including negative differences.", "",
        "| Hypothesis | Role | Positive priority scenarios | Result |",
        "| --- | --- | --- | --- |",
    ]
    for name in ("H1", "H2", "H3"):
        item = decision[name]
        scenes = ", ".join(item["positive_priority_scenes"]) or "None"
        status = "Pass" if item["passed"] else "Fail"
        lines.append(f"| {name} | {item['role'].replace('_', ' ')} | {scenes} | {status} |")
    harm_scenes = ", ".join(decision["H1"]["harm_scenes"]) or "None"
    lines.extend([
        "", f"H1 scenarios with an upper interval bound below {HARM_MARGIN:g} — {harm_scenes}.",
        f"The prespecified interpretation branch is `{decision['interpretation_branch']}`.", "",
        "- `absolute.csv` reports held-out returns for each method.",
        "- `paired.csv` reports paired changes and seed-level mean differences.",
        "- `decomposition.csv` reports held-out changes across the four stages.",
        "- `five_seed_summary.csv` reports descriptive results that include the selection seeds.",
        "- `manifest.json` records the verified inputs and the output digests.", "",
    ])
    return "\n".join(lines)


def aggregate(manifest: Path, outputs: Path, reference: Path, e2_reference: Path, output: Path,
              *, project_root: Path | None = None) -> dict:
    from e3_pairing import load_verified_e3

    plan, evidence, scores = load_verified_e3(
        manifest, outputs, reference, project_root or ROOT, tuning=e2_reference
    )
    tables, decision = build_tables(plan, scores)
    output.mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        write_csv(output / f"{key}.csv", rows)
    write_json(output / "decision.json", decision)
    (output / "report.md").write_text(report_text(plan, decision), encoding="utf-8")

    files = [*(f"{name}.csv" for name in tables), "decision.json", "report.md"]
    result = {
        "schema_version": 1,
        "stage": "e3",
        "status": "complete",
        "selection": plan["selection"],
        "evidence": evidence,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "confidence_level": 0.95},
        "decision": decision,
        "files": {name: sha256((output / name).read_bytes()).hexdigest() for name in files},
    }
    write_json(output / "manifest.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="P2a raw-output root")
    parser.add_argument("--e2-reference", type=Path, required=True, help="E2 raw-output root")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    aggregate(
        args.manifest, args.outputs, args.reference, args.e2_reference, args.output,
        project_root=args.project_root,
    )


if __name__ == "__main__":
    main()
