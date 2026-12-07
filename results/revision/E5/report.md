# Hopper E5 network trace replay

Hopper reused the E2 setting τ=12 and α=0.90 across five training seeds.
Each seed used 20 paired episodes per method on each of five network traces at native and x4 delay scale.
The x4 scale multiplies the one-way RTT proxy before discretization.
The control environment and model remain unchanged.

**Overall E5 result** Passed.

- Improvement over direct in both scales passed.
- No trace-scale harm against in-order age passed.
- Improvement over full hazard at x4 passed.

Trace-level effects use paired, seed-first bootstrap intervals.
The pooled effects give each of the five traces equal weight and preserve pairing across traces and methods.
See `absolute.csv`, `paired_by_trace.csv`, `paired_by_scale.csv` and `decision.json`.
