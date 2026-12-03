# E2 Hopper decay and quantile selection

The analysis verifies 5280 newly evaluated episodes and 480 archived in-order episodes on Tesla T4. The two selection training seeds are 101 and 102. The same-session in-order preflight matches all 20 archived episodes bitwise.

**Selected decay τ=12 and quantile α=0.9.** 5 of 9 candidates met the prespecified -300 return-difference margin in all 12 scenarios. Among feasible candidates, rank uses the exact mean paired difference across the four priority scenarios, followed by larger α and larger τ for ties. When no candidate is feasible, rank uses the best worst-scene difference before those criteria. Maximin fallback used **False**.

| Before filter | After filter | Decay τ | Quantile α | Priority mean | Worst-scene mean | Violations |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 12 | 0.9 | 280.659802 | -10.540695 | — |
| 2 | 2 | 8 | 0.9 | 272.835852 | -4.855985 | — |
| 3 | 3 | 48 | 0.9 | 249.019874 | -21.569476 | — |
| 4 | 4 | 12 | 0.75 | 159.770439 | -216.231264 | — |
| 5 | 5 | 8 | 0.75 | 81.697754 | -293.914329 | — |
| 6 | — | 48 | 0.75 | 67.776843 | -353.310461 | markov_switching (-353.310) |
| 7 | — | 8 | 0.6 | -22.856770 | -1495.945036 | fixed_delay_16 (-1495.945), iid_in_support (-549.650), markov_switching (-468.795), changepoint_in_support (-350.198) |
| 8 | — | 12 | 0.6 | -40.657596 | -600.611480 | iid_in_support (-600.611), markov_switching (-533.417), changepoint_in_support (-417.982) |
| 9 | — | 48 | 0.6 | -134.088701 | -769.140024 | iid_in_support (-537.874), markov_switching (-769.140), changepoint_in_support (-405.491), ood_changepoint (-329.171) |

The absolute and paired tables cover all 12 scenarios. The τ=12 ACK-MAP and full hazard rows are descriptive mechanism controls. The preregistered grid alone determines the locked tuple. The later five-seed ACK-MAP contrast uses the τ=48 method.
