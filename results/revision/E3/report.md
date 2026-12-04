# E3 Hopper held-out evaluation

E2 locked the upper-quantile method at τ = 12 and α = 0.90.
H1 and H2 use held-out training seeds 103–105. Prespecified H3 combines five seeds.
Training seeds 101 and 102 were used to select the upper-quantile parameters.

The estimates use raw Hopper return and 20 episode pairs per seed and scenario.
The 95% percentile intervals use 10,000 seed-first resamples with seed 20261124.
All 12 scenarios are reported, including negative differences.

| Hypothesis | Role | Positive priority scenarios | Result |
| --- | --- | --- | --- |
| H1 | confirmatory | drifting_to_long_delay, ood_changepoint | Pass |
| H2 | prespecified secondary | markov_switching, ood_support_shift, ood_changepoint | Pass |
| H3 | prespecified secondary | fixed_delay_8, ood_support_shift | Pass |

H1 scenarios with an upper interval bound below -100 — None.
The prespecified interpretation branch is `confirmatory_support_vs_in_order`.

- `absolute.csv` reports held-out returns for each method.
- `paired.csv` reports paired changes and seed-level mean differences.
- `decomposition.csv` reports held-out changes across the four stages.
- `five_seed_summary.csv` reports descriptive results that include the selection seeds.
- `manifest.json` records the verified inputs and the output digests.
