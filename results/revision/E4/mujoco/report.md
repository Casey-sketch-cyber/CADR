# E4 MuJoCo results

Walker2d and HalfCheetah completed 70 configurations and 6,500 formal episodes on Colab Tesla T4.
Each method and scenario used 20 paired episodes for each of five frozen training seeds.
The upper-quantile controller used the prespecified values of 12 for tau and 0.90 for alpha.
The Hopper hardware check, both task reproducibility checks, and all ten bitwise clean comparisons passed.

| Task | Formal configurations | Formal episodes |
| --- | ---: | ---: |
| halfcheetah | 35 | 2,500 |
| walker2d | 35 | 4,000 |

The primary endpoint for these tasks is mean raw return.
Intervals use 10,000 seed-first bootstrap draws with seed 20261124.
Contrasts preserve episode pairing. Pooled contrasts weight the prespecified scenarios equally.
The timing file describes synchronized controller calls for the prespecified Walker2d timing configurations.

| Task | Pooled comparator for upper quantile | Mean difference | 95% CI |
| --- | --- | ---: | --- |
| halfcheetah | `in_order_age` | +62.42 | [+1.51, +124.27] |
| halfcheetah | `full_hazard` | -341.60 | [-509.64, -192.88] |
| walker2d | `in_order_age` | +156.39 | [+14.63, +300.36] |
| walker2d | `full_hazard` | +445.30 | [+195.64, +681.23] |

Walker2d had 0/4 priority scenarios with a positive 97.5% lower bound against in-order age in the first Holm–Rüger step. The count at 95% was 1/4.
Walker2d had 2/4 priority scenarios with a positive 95% lower bound against full hazard. The prespecified Walker2d H2 threshold requires three.
Walker2d did not trigger the prespecified scenario-level harm criterion.
HalfCheetah had 3/4 priority scenarios with a positive 95% lower bound against direct control. The prespecified safety check against in-order age passed.
The HalfCheetah pooled loss against full hazard triggered F2.
The point estimates for pooled gains over in-order age, expressed as a percentage of clean direct return, were 0.59% for HalfCheetah, 2.56% for Walker2d, and 7.74% for the pinned E3 Hopper reference.

StackCube has zero of 1,100 formal episodes because the frozen HDF5 demonstrations could not be recovered.
The joint transfer test and the prespecified E4 write-up case remain pending.
