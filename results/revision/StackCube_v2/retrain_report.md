# StackCube v2 dynamics retraining

Status: `passed`.

| Seed | One-step MSE | v1 | New/v1 | 8-step MSE | v1 | New/v1 | Final loss | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 101 | 0.018904294 | 0.018066082 | 1.046397 | 0.047574773 | 0.044961508 | 1.0581223 | 0.0017710415 | 152.8 |
| 102 | 0.033801547 | 0.032366288 | 1.0443443 | 0.10948137 | 0.10590139 | 1.0338048 | 0.0033212283 | 155.6 |
| 103 | 0.036039294 | 0.034563335 | 1.042703 | 0.098571396 | 0.092856535 | 1.0615451 | 0.0011311462 | 155.2 |
| 104 | 0.003554483 | 0.0034888946 | 1.0187992 | 0.032645264 | 0.022693475 | 1.4385308 | 0.0018249855 | 153.4 |
| 105 | 0.0021556415 | 0.0022010607 | 0.97936485 | 0.022670775 | 0.02926463 | 0.77468176 | 0.0035144815 | 154.0 |

Structure gate: True.
Error gate: True.

The 1.25× checks use the archived full-split metric (mean member MSE). The 5× member check uses the full-split MSE of the ensemble-mean prediction.

| Metric | Statistic | Observed | Archived | 1.25× limit | Passed |
| --- | --- | ---: | ---: | ---: | --- |
| One-step MSE | mean | 0.018891052 | 0.018137132 | 0.022671415 | True |
| One-step MSE | max | 0.036039294 | 0.034563335 | 0.043204168 | True |
| 8-step MSE | mean | 0.062188715 | 0.059135507 | 0.073919384 | True |
| 8-step MSE | max | 0.10948137 | 0.10590139 | 0.13237673 | True |

| Seed | Train/validation episodes | Train/validation transitions | Member MSE range | Member MSE SD | Predictive disagreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| 101 | 891/99 | 96591/10829 | 0.01610239–0.021922574 | 0.0020582181 | 0.0014430542 |
| 102 | 891/99 | 96874/10546 | 0.032331297–0.037735454 | 0.0020093623 | 0.0010535992 |
| 103 | 891/99 | 96001/11419 | 0.03250349–0.043640182 | 0.0039120581 | 0.0019381987 |
| 104 | 891/99 | 96726/10694 | 0.0034352742–0.0037441886 | 0.00011197773 | 0.00026824803 |
| 105 | 891/99 | 96714/10706 | 0.0020908947–0.002227166 | 5.5284977e-05 | 0.00024528004 |

Normalization fingerprints, each member's MSE, and checkpoint pins are in `retrain_summary.json`.
