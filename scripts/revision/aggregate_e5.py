"""Report the prespecified Hopper E5 trace contrasts after both gates pass."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np

from aggregate_t6 import BOOTSTRAP_SEED, RESAMPLES, interval, means_and_bootstrap, write_csv, write_json
from e5_pairing import load_verified_e5
from prepare_e5 import EVAL_EPISODES, METHODS, ROOT, SCALES, SCENARIOS, SEEDS, TRACE_IDS


UPPER = "upper_quantile"
IN_ORDER = "in_order_age"
FULL = "full_hazard"
DIRECT = "direct"
HARM_MARGIN = -100.0


def summarize(samples: np.ndarray) -> dict:
    if samples.shape != (len(SEEDS), EVAL_EPISODES) or not np.isfinite(samples).all():
        raise ValueError("expected a finite, fully paired 5 × 20 E5 matrix")
    point, draws = means_and_bootstrap(samples)
    low, high = interval(draws)
    return {
        "mean_raw_return": float(point), "ci95_low": low, "ci95_high": high,
        "training_seeds": "|".join(map(str, SEEDS)), "seed_count": len(SEEDS), "episodes_per_seed": EVAL_EPISODES,
        **{f"seed{seed}_mean": float(row.mean()) for seed, row in zip(SEEDS, samples, strict=True)},
    }


def decision_for(trace_rows: list[dict], scale_rows: list[dict]) -> dict:
    by_trace = {(row["scenario"], row["method"], row["baseline"]): row for row in trace_rows}
    by_scale = {(row["scale"], row["method"], row["baseline"]): row for row in scale_rows}
    direct_pass = {scale: by_scale[scale, UPPER, DIRECT]["ci95_low"] > 0 for scale in SCALES}
    harm = [scene for scene in SCENARIOS if by_trace[scene, UPPER, IN_ORDER]["ci95_high"] < HARM_MARGIN]
    full_pass = by_scale["x4", UPPER, FULL]["ci95_low"] > 0
    return {
        "role": "independent_external_validation", "confidence_level": 0.95,
        "passed": all(direct_pass.values()) and not harm and full_pass,
        "upper_quantile_vs_direct_positive_both_scales": {
            "passed": all(direct_pass.values()), "scales": direct_pass,
        },
        "upper_quantile_vs_in_order_no_harm": {
            "passed": not harm, "harm_margin_raw_return": HARM_MARGIN, "harm_scenarios": harm,
        },
        "upper_quantile_vs_full_hazard_tau48_positive_x4": {"passed": full_pass},
    }


def build_tables(scores: dict) -> tuple[dict, dict]:
    required = {(seed, method, scene) for seed in SEEDS for method in METHODS for scene in SCENARIOS}
    if set(scores) != required:
        raise ValueError("E5 aggregation requires all seed × method × trace-scale combinations")
    samples = {(method, scene): np.stack([scores[seed, method, scene] for seed in SEEDS])
               for method in METHODS for scene in SCENARIOS}
    absolute, paired, pooled = [], [], []
    contrasts = tuple((later, earlier) for earlier, later in combinations(METHODS, 2))
    for trace in TRACE_IDS:
        for scale in SCALES:
            scene = f"{trace}_{scale}"
            identity = {"trace": trace, "scale": scale, "scenario": scene}
            for method in METHODS:
                absolute.append({**identity, "method": method, **summarize(samples[method, scene])})
            for method, baseline in contrasts:
                delta = samples[method, scene] - samples[baseline, scene]
                paired.append({**identity, "method": method, "baseline": baseline, **summarize(delta)})
    for scale in SCALES:
        for method, baseline in contrasts:
            paired_by_trace = [samples[method, f"{trace}_{scale}"] - samples[baseline, f"{trace}_{scale}"]
                               for trace in TRACE_IDS]
            # Use the same sampled seed/episode coordinates across traces and keep traces equally weighted.
            average = np.stack(paired_by_trace).mean(axis=0)
            pooled.append({"scale": scale, "method": method, "baseline": baseline, "trace_count": len(TRACE_IDS),
                           **summarize(average)})
    return {"absolute": absolute, "paired_by_trace": paired, "paired_by_scale": pooled}, decision_for(paired, pooled)


def report_text(decision: dict) -> str:
    keys = (
        ("upper_quantile_vs_direct_positive_both_scales", "Improvement over direct in both scales"),
        ("upper_quantile_vs_in_order_no_harm", "No trace-scale harm against in-order age"),
        ("upper_quantile_vs_full_hazard_tau48_positive_x4", "Improvement over full hazard at x4"),
    )
    overall = "Passed" if decision["passed"] else "Did not pass"
    lines = [
        "# Hopper E5 network trace replay", "",
        "Hopper reused the E2 setting τ=12 and α=0.90 across five training seeds.",
        "Each seed used 20 paired episodes per method on each of five network traces at native and x4 delay scale.",
        "The x4 scale multiplies the one-way RTT proxy before discretization.",
        "The control environment and model remain unchanged.", "",
        f"**Overall E5 result** {overall}.", "",
    ]
    for key, label in keys:
        status = "passed" if decision[key]["passed"] else "did not pass"
        lines.append(f"- {label} {status}.")
    lines.extend([
        "", "Trace-level effects use paired, seed-first bootstrap intervals.",
        "The pooled effects give each of the five traces equal weight and preserve pairing across traces and methods.",
        "See `absolute.csv`, `paired_by_trace.csv`, `paired_by_scale.csv` and `decision.json`.", "",
    ])
    return "\n".join(lines)


def aggregate(manifest: Path, outputs: Path, reference: Path, output: Path, *, project_root: Path = ROOT) -> dict:
    plan, evidence, scores = load_verified_e5(manifest, outputs, reference, project_root)
    tables, decision = build_tables(scores)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / f"{name}.csv", rows)
    write_json(output / "decision.json", decision)
    (output / "report.md").write_text(report_text(decision), encoding="utf-8")
    files = [*(f"{name}.csv" for name in tables), "decision.json", "report.md"]
    value = {
        "schema_version": 1, "stage": "e5", "status": "complete", "task": "hopper",
        "selection": plan["selection"], "evidence": evidence, "decision": decision,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": RESAMPLES, "confidence_level": 0.95,
                      "unit": "training_seed_then_episode_pair"},
        "files": {name: sha256((output / name).read_bytes()).hexdigest() for name in files},
    }
    write_json(output / "manifest.json", value)
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "outputs", "reference", "output", "project-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    aggregate(args.manifest, args.outputs, args.reference, args.output, project_root=args.project_root)


if __name__ == "__main__":
    main()
