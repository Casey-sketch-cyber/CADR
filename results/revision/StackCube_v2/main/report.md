# StackCube v2 main experiment

Status `SC_safe_parity` after 1,100 formal episodes.

The upper-quantile controller uses τ = 12 and α = 0.90. The full-hazard baseline uses τ = 24.
Intervals use 10,000 paired hierarchical bootstrap draws with seed 20261124.
All effects use percentage points. Pooled contrasts weight the three priority scenarios equally.

| Hypothesis | Passed | Positive priority scenarios |
| --- | --- | --- |
| SC-H1 | False | ood_changepoint |
| SC-H2 | False | None |

SC-F1 triggered — False.
SC-F2 triggered — False.
SC-F3 passed for all five seeds. The clean comparison is between direct execution and upper quantile. SC-F1 uses the four delayed scenes with an in-order baseline. Its clean contrast is unmeasured.

Post-change paired intervals require complete episode coverage. Timing is descriptive for training seed 101.
