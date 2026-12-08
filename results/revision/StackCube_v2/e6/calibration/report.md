# StackCube E6 calibration

The 240 verified episodes yield α̂ = 0.50. The preregistered point-estimate prediction 0.40 < α̂ ≤ 0.75 passed.

| Delay scenario | Underestimation cost (pp) | Overestimation cost (pp) |
| --- | ---: | ---: |
| fixed_delay_2 | 13.050 | 11.800 |
| fixed_delay_4 | 14.037 | 14.325 |

Offsets are privileged, applied at every decision after the first physical packet arrives. Costs use episode-level success occupancy, equally weighted across seeds and then scenarios. The calibration divides positive costs by the measured mean absolute offset when clipping occurs.

The cost intervals are descriptive paired hierarchical bootstrap intervals. They use the observed offset magnitude as a fixed normalization. The held-out experiment requires independent review and a hash-pinned calibration value.
