# E1 Hopper age-offset mechanism diagnostic

320 privileged episodes on Tesla T4 use frozen Hopper checkpoints. Offsets start with the first arrival of a post-reset observation packet.

Contrasts use raw episode return with two equal-weight training seeds and 95% paired hierarchical bootstrap intervals. This diagnostic reports mechanism evidence for the two reviewed scenes.

| Scenario | Contrast | Mean [95% CI] | Seed 101 | Seed 102 |
| --- | --- | ---: | ---: | ---: |
| fixed_delay_2 | R(-1) − R(+1) | -1735.801 [-2023.810, -1431.742] | -1588.493 | -1883.108 |
| fixed_delay_2 | R(-2) − R(+2) | -416.152 [-576.001, -216.955] | -299.063 | -533.241 |
| drifting_to_long_delay | R(-1) − R(+1) | -1381.121 [-1814.578, -866.049] | -1691.759 | -1070.484 |
| drifting_to_long_delay | R(-2) − R(+2) | -645.882 [-966.854, -241.447] | -836.319 | -455.445 |

The offset diagnostics pool sums and clipping counts only over eligible decisions. They also record the number of decisions before eligibility. A blank rate indicates zero eligible decisions across the pooled seeds.
