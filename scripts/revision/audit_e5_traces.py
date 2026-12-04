"""Audit the packet delays consumed by the frozen Hopper E5 trace replays."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from math import ceil, isfinite
from pathlib import Path
from random import Random
import sys

from prepare_e5 import ROOT, TRACE_ROOT, reviewed_plan


# These imports are also available on a CPU-only Colab runtime.
sys.path.insert(0, str(ROOT / "src"))
from dt_corl_delay.channel import DelayedObservationChannel
from dt_corl_delay.delay_process import TraceDelay
from dt_corl_delay.network_traces import _delay_steps


def checked_trace(root: Path, pin: dict) -> Path:
    root = root.resolve()
    path = (root / pin["trace_path"]).resolve()
    if (
        not path.is_relative_to(root) or path.stat().st_size != pin["bytes"]
        or sha256(path.read_bytes()).hexdigest() != pin["sha256"]
    ):
        raise ValueError(f"trace differs from its frozen pin: {pin['trace_id']}")
    return path


def percentile(counts: Counter, percentage: int) -> int:
    target = ceil(percentage * counts.total() / 100)
    for delay, count in sorted(counts.items()):
        target -= count
        if target <= 0:
            return delay
    raise ValueError("cannot summarize an empty trace")


def out_of_order(delays: list[int], durations: list[int], cap: int) -> int:
    """Count delayed packets overtaken by a newer packet in one cyclic period."""
    process = TraceDelay(delays, durations, random_start=False, cycle=True)
    channel = DelayedObservationChannel(process, Random(0), ack_lag=1)
    channel.reset(0)
    cycle = process.total_steps
    burn = ((cap + cycle - 1) // cycle) * cycle
    end = burn + cycle
    latest, reordered = 0, 0
    for step in range(1, end + cap + 1):
        channel.send(0, generated_step=step)
        for parcel in channel.advance(step).delivered_packets:
            if burn < parcel.generated_step <= end and parcel.generated_step < latest:
                reordered += 1
            latest = max(latest, parcel.generated_step)
    return reordered


def cap_cause(row: dict, delay: int, scale: int, plan: dict, *, wifi: bool) -> str | None:
    cap = plan["max_delay"]
    outage = int(row["is_inferred_outage"])
    if outage not in (0, 1) or (wifi and int(row["success"]) != 1 - outage):
        raise ValueError("inconsistent recorded network outage")
    if outage:
        if delay != cap or row["rtt_ms"].strip():
            raise ValueError("outage rows must use the cap and have no measured RTT")
        return "failed_probe" if wifi else "gap_outage"
    rtt = float(row["rtt_ms"])
    if not isfinite(rtt) or rtt < 0:
        raise ValueError("invalid processed RTT measurement")
    raw = _delay_steps(rtt, plan["control_period_ms"], plan["one_way_factor"] * scale, cap + 1)
    if min(cap, raw) != delay:
        raise ValueError("processed delay disagrees with the frozen converter and displayed RTT")
    if delay == cap:
        return "measured_clipped" if raw > cap else "measured_exact"
    return None


def summarize_trace(rows: list[dict], pin: dict, scale_name: str, plan: dict) -> dict:
    scale = plan["trace_scales"][scale_name]
    column = f"delay_steps_x{scale}"
    cap = plan["max_delay"]
    delays, durations = [], []
    counts, causes = Counter(), Counter()
    for row in rows:
        delay, duration = int(row[column]), int(row["duration_steps"])
        if not 0 <= delay <= cap or duration <= 0:
            raise ValueError(f"invalid E5 delay or duration for {pin['trace_id']}/{scale_name}")
        reason = cap_cause(row, delay, scale, plan, wifi=pin["trace_id"].startswith("wifi_"))
        if reason is not None:
            causes[reason] += duration
        counts[delay] += duration
        delays.append(delay)
        durations.append(duration)
    steps = counts.total()
    if not steps or counts[cap] != causes.total():
        raise ValueError("E5 cap causes do not cover all capped trace steps")

    def pct(count: int) -> str:
        return f"{100 * count / steps:.6f}"

    return {
        "trace": pin["trace_id"], "scale": scale_name, "control_steps": steps,
        "p50_delay_steps": percentile(counts, 50), "p95_delay_steps": percentile(counts, 95),
        "p99_delay_steps": percentile(counts, 99), "max_delay_steps": max(counts),
        "pct_delay_zero": pct(counts[0]), "pct_delay_at_cap": pct(counts[cap]),
        "pct_at_cap_measured_clipped": pct(causes["measured_clipped"]),
        "pct_at_cap_measured_exact": pct(causes["measured_exact"]),
        "pct_at_cap_inferred_5g_gap": pct(causes["gap_outage"]),
        "pct_at_cap_failed_wifi_probe": pct(causes["failed_probe"]),
        "pct_out_of_order_arrivals": pct(out_of_order(delays, durations, cap)),
        "trace_sha256": pin["sha256"],
    }


def audit_content(plan: dict, trace_root: Path) -> bytes:
    output = []
    required = {"duration_steps", "rtt_ms", "is_inferred_outage", "delay_steps_x1", "delay_steps_x4"}
    for pin in plan["traces"]:
        path = checked_trace(trace_root, pin)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"missing converter columns for {pin['trace_id']}")
            rows = list(reader)
        for scale in ("native", "x4"):
            output.append(summarize_trace(rows, pin, scale, plan))
    with StringIO(newline="") as buffer:
        writer = csv.DictWriter(buffer, fieldnames=output[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
        return buffer.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--trace-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan, _ = reviewed_plan(args.project_root.resolve())
    result = audit_content(plan, args.trace_root or args.project_root / TRACE_ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result)


if __name__ == "__main__":
    main()
