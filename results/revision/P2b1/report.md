# P2b-1 Hopper age-offset diagnostic

The analysis paired 800 new privileged offset episodes with 200 archived oracle-zero reference episodes across two training seeds. A separate same-session check reproduced all 20 archived zero-offset episodes bitwise.

The endpoint is raw Hopper return, with equal training-seed weights and paired 95% bootstrap intervals. The table shows negative offset minus positive offset. IID is descriptive.

| Scenario | Role | −1 vs +1 | −2 vs +2 |
| --- | --- | ---: | ---: |
| fixed_delay_4 | Decision | -1240.870 [-1759.843, -728.459] | 10.061 [-170.821, 180.957] |
| fixed_delay_8 | Decision | 134.498 [-190.918, 391.647] | -58.778 [-60.715, -55.552] |
| markov_switching | Decision | -1243.598 [-1704.263, -711.117] | -442.853 [-805.000, -90.644] |
| ood_support_shift | Decision | -166.906 [-409.536, 1.066] | -86.615 [-118.078, -69.069] |
| iid_in_support | Descriptive | -1298.618 [-1658.146, -869.808] | -1061.667 [-1499.511, -525.320] |

Preregistered prediction passed **False**. Both offset pairs must have a negative interval in at least three of the four decision scenarios.

The paired CSV records each training seed's return difference. The offset diagnostics report realized shifts and complete clipping rates pooled over decision steps. The two seeds support this diagnostic and leave independent generalization untested.
