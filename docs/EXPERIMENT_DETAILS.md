# Experiment details

This page holds what the paper *Err on the Old Side: Compensating Unknown Network Delays for Pretrained Robot Policies*
leaves out: settings, random seeds, confidence intervals, the result of every rule under every delay pattern, the
criteria that were fixed before the runs, and two further tasks.

Every table between the comments `<!-- table: ... -->` and `<!-- end -->` is written by
[`scripts/revision/write_experiment_details.py`](../scripts/revision/write_experiment_details.py) from the result files in
[`results/revision`](../results/revision) and [`paper/figures/source_tables`](../paper/figures/source_tables). A test checks
that they are up to date. Values in brackets are 95% confidence intervals.

1. [Names](#1-names)
2. [Policies, models and data](#2-policies-models-and-data)
3. [Delay patterns](#3-delay-patterns)
4. [Evaluation](#4-evaluation)
5. [How the two parameters were chosen](#5-how-the-two-parameters-were-chosen)
6. [Main results by delay pattern](#6-main-results-by-delay-pattern)
7. [Recorded networks](#7-recorded-networks)
8. [Second evaluation](#8-second-evaluation)
9. [All gains with intervals](#9-all-gains-with-intervals)
10. [What a wrong age costs, and the α that follows](#10-what-a-wrong-age-costs-and-the-α-that-follows)
11. [The estimator](#11-the-estimator)
12. [Criteria fixed before the runs](#12-criteria-fixed-before-the-runs)
13. [Further tasks](#13-further-tasks)
14. [Runtime](#14-runtime)
15. [Open points](#15-open-points)
16. [Rebuilding tables and figures](#16-rebuilding-tables-and-figures)

## 1. Names

| Paper | Code | Meaning |
| --- | --- | --- |
| No compensation | `direct` | The old observation goes straight to the policy. |
| Averaging | `full_hazard` | The actions for all possible ages are averaged by probability. |
| Most likely age | `ack_map_hazard` | Act on the single most likely age. |
| Oldest age | `in_order_age` | Act on the oldest possible age, which is the true one when packets arrive in order. |
| Old side (ours) | `upper_quantile` | Act on the smallest age that the observation, with probability at least α, does not exceed. |
| Old side, computed α | `upper_quantile_calibrated` | The same rule with the α that follows from the measured costs (Section 10). |
| True age | `cadr_oracle_age` | The controller is told the exact age. For reference only. |

"Short memory" means τ = 12, the value of our rule. Averaging otherwise uses its original value, τ = 48 for the legged
robots and τ = 24 for StackCube. The most likely age uses τ = 12, unless a table says "long memory" (τ = 48).

## 2. Policies, models and data

| | Hopper, Walker2d, HalfCheetah | StackCube |
| --- | --- | --- |
| Data | Minari `mujoco/{hopper,walker2d,halfcheetah}/medium-v0` | Official ManiSkill 3.0.1 state demonstrations, replayed for `pd_ee_delta_pos` |
| Policy | Implicit Q-learning, two hidden layers of 256 units | Official ManiSkill diffusion policy: 2 observations in, 16 actions planned, 8 executed |
| Policy training | 500,000 steps, batch 256, learning rate 3e-4, discount 0.99, expectile 0.7, temperature 3.0 | 30,000 steps, 100 demonstrations |
| Learned model | 5 networks with two hidden layers of 256 units (SiLU), AdamW, learning rate 3e-4, weight decay 1e-5, gradient clipping at 10 | the same |
| Model training | 50,000 steps, batch 1,024 | 20,000 steps, batch 512 |
| Longest delay D, window W | 32 and 128 steps | 8 and 64 steps |

There are five independently trained policies per robot (training seeds 101 to 105), each with its own model. Nothing was
trained on delayed data, and nothing was changed after training. The StackCube models were trained again with the original
settings because the original data file was lost. Their mean one-step validation error is 0.0189, compared with 0.0181 for
the original models ([report](../results/revision/StackCube_v2/retrain_report.md)).

## 3. Delay patterns

Delays are in control steps. Weights follow the order of the listed delays.

| Pattern | Hopper, Walker2d, HalfCheetah (1,000 steps) | StackCube (200 steps) |
| --- | --- | --- |
| Jitter | {0, 1, 2} with weights .65, .25, .10 | – |
| Switching | {0, 1, 2} (.65, .25, .10) and {3, 5, 7} (.20, .45, .35); stays with probability .96 and .90 | {0, 1} (.8, .2) and {2, 3, 5} (.2, .5, .3); stays with probability .97 and .88 |
| Small jump | at step 250 from {0, 1, 2} (.7, .2, .1) to {2, 3, 5} (.15, .45, .40) | – |
| Drift | {0, 1, 2, 5, 8}, from (.7, .2, .1, 0, 0) to (.05, .05, .1, .4, .4) over 1,000 steps | {0, 1, 2, 4, 6, 8}, from (.75, .2, .05, 0, 0, 0) to (.05, .05, .1, .2, .3, .3) over 200 steps |
| Long delay | {8, 12, 16} with weights .20, .45, .35 | – |
| Large jump | at step 250 from {0, 1, 2} (.6, .3, .1) to {5, 8, 11} (.15, .45, .40) | at step 50 from {0, 1} (.8, .2) to {4, 6, 8} (.2, .5, .3) |

The names in the code are `iid_in_support`, `markov_switching`, `changepoint_in_support`, `drifting_to_long_delay`
(`ood_drifting` on StackCube), `ood_support_shift` and `ood_changepoint`.

## 4. Evaluation

| Test | Policies | Runs per policy and pattern | Evaluation seed |
| --- | --- | ---: | ---: |
| Hopper, main comparison | 103–105 | 20 | 31000001 |
| Hopper, choice of τ and α | 101, 102 | 20 | 31000001 |
| Walker2d, main comparison | 101–105 | 20 | 31000001 |
| StackCube, main comparison | 101–105 | 10 | 51000007 |
| Recorded networks (Hopper) | 101–105 | 20 | 52000009 |
| Second evaluation, legged robots | 103–105 | 20 | 41000001 |
| Second evaluation, StackCube | 103–105 | 20 | 61000007 |
| Wrong age, legged robots | 101, 102 | 20 | 31000001 |
| Wrong age, StackCube | 101, 102 | 20 | 51000007 |

- Within a test, all rules start from the same states and meet the same delays, so the comparisons are paired.
- An acknowledgement arrives one step after its packet. No acknowledgement is lost.
- *Return* is the raw sum of rewards. A run counts as *finished* when it reaches all 1,000 steps. *Time stacked* is the share
  of the 200 steps during which the cube is stacked.
- Intervals come from 10,000 paired bootstrap resamples (policies first, then runs; seed 20261124).
- Averages give every delay pattern the same weight.
- All runs behind the tables were made on NVIDIA T4 GPUs. The run in Fig. 5 was replayed on another GPU to store its poses.
  Over the 60 runs of this delay pattern, the mean returns of the replay differ from the reported ones by 11 to 20 points.
- The run in Fig. 5 is the median of these 60 runs by gain over averaging. It was fixed before any pose was seen. Our rule
  has the higher return in 51 of the 60 runs against averaging and in 43 against the oldest age. In the run shown, the
  oldest-age robot falls at step 904, 15 steps after ours.

## 5. How the two parameters were chosen

Nine combinations were compared on Hopper with the two policies 101 and 102. A combination was dropped if it lost more than
300 points to the oldest age under any of the twelve patterns (six random, six constant). Among the others, the one with the
best mean gain over the oldest age under switching, drift, long delay and large jump was kept. The choice was τ = 12 and
α = 0.90. It was not changed afterwards.

<!-- table: selection_grid -->
| Rank | τ | α | Mean gain, four patterns | Worst single pattern | Kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 12 | 0.90 | +280.7 | −10.5 | yes |
| 2 | 8 | 0.90 | +272.8 | −4.9 | yes |
| 3 | 48 | 0.90 | +249.0 | −21.6 | yes |
| 4 | 12 | 0.75 | +159.8 | −216.2 | yes |
| 5 | 8 | 0.75 | +81.7 | −293.9 | yes |
| 6 | 48 | 0.75 | +67.8 | −353.3 | no |
| 7 | 8 | 0.60 | −22.9 | −1,495.9 | no |
| 8 | 12 | 0.60 | −40.7 | −600.6 | no |
| 9 | 48 | 0.60 | −134.1 | −769.1 | no |
<!-- end -->

The next table is the source of Fig. 7b. The return is the mean over the six random patterns and the same two policies. The
accuracy depends only on the delays: it is the share of new observations, from step 200 on, whose age the rule finds exactly,
takes to be too new or takes to be too old, in 20 replays per pattern.

<!-- table: lean -->
| Memory | α | Exact age (%) | Too new (%) | Too old (%) | Return |
| --- | ---: | ---: | ---: | ---: | ---: |
| τ = 8 | 0.6 | 70.2 | 9.1 | 20.7 | 2,622 |
| τ = 8 | 0.75 | 68.6 | 3.1 | 28.3 | 2,767 |
| τ = 8 | 0.9 | 63.8 | 0.6 | 35.7 | 2,970 |
| τ = 8 | 1 | 52.7 | 0.0 | 47.3 | 2,787 |
| τ = 12 | 0.6 | 72.1 | 8.4 | 19.6 | 2,590 |
| τ = 12 | 0.75 | 68.5 | 3.2 | 28.3 | 2,834 |
| τ = 12 | 0.9 | 65.5 | 0.6 | 33.9 | 3,003 |
| τ = 12 | 1 | 52.7 | 0.0 | 47.3 | 2,787 |
| τ = 48 | 0.6 | 72.7 | 11.6 | 15.7 | 2,540 |
| τ = 48 | 0.75 | 67.5 | 4.8 | 27.8 | 2,769 |
| τ = 48 | 0.9 | 66.2 | 0.8 | 33.0 | 2,954 |
| τ = 48 | 1 | 52.7 | 0.0 | 47.3 | 2,787 |
<!-- end -->

In the main comparison, averaging keeps its original memory. On Hopper this serves it better: the short memory helps a little
under random delays (Section 6) but costs more under constant ones. The table shows Hopper with the policies 103 to 105. The
second evaluation (Section 8) also tests averaging with the short memory on all three robots.

<!-- table: constant_delays -->
| Delay pattern | Averaging | Averaging, short memory | Most likely age | Oldest age | Old side (ours) | True age |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No delay | 3,387 | 3,387 | 3,387 | 3,387 | 3,387 | 3,387 |
| Constant, 1 step | 3,336 | 3,232 | 3,495 | 3,495 | 3,495 | 3,495 |
| Constant, 2 steps | 3,383 | 3,167 | 3,511 | 3,511 | 3,511 | 3,511 |
| Constant, 4 steps | 2,922 | 2,196 | 3,197 | 3,197 | 3,197 | 3,197 |
| Constant, 8 steps | 1,650 | 1,164 | 2,628 | 2,628 | 2,628 | 2,628 |
| Constant, 16 steps | 1,258 | 704 | 1,318 | 1,318 | 1,318 | 1,318 |
<!-- end -->

With constant delays, the oldest age is the true age, so our rule, the oldest-age rule and the true age give identical runs.

## 6. Main results by delay pattern

**Hopper, return** (policies 103–105)

<!-- table: hopper -->
| Delay pattern | No compensation | Averaging | Averaging, short memory | Most likely age | Oldest age | Old side (ours) | True age |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jitter | 1,474 [1,319, 1,747] | 2,827 [2,478, 3,206] | 2,780 [2,405, 3,160] | 2,673 [2,336, 3,056] | 3,184 [2,935, 3,434] | 3,261 [3,038, 3,451] | 3,409 [3,171, 3,580] |
| Switching | 287 [191, 393] | 1,845 [1,605, 2,104] | 2,149 [1,836, 2,486] | 2,148 [1,880, 2,427] | 2,792 [2,499, 3,069] | 2,978 [2,639, 3,267] | 3,319 [2,941, 3,605] |
| Small jump | 1,024 [992, 1,064] | 2,906 [2,527, 3,341] | 2,970 [2,629, 3,344] | 2,617 [2,302, 2,982] | 3,150 [2,884, 3,415] | 3,293 [3,103, 3,464] | 3,355 [3,115, 3,551] |
| Drift | 1,266 [1,205, 1,328] | 2,776 [2,357, 3,179] | 2,744 [2,367, 3,145] | 2,591 [2,253, 2,954] | 2,755 [2,499, 2,993] | 3,078 [2,789, 3,312] | 3,328 [3,089, 3,525] |
| Long delay | 4 [4, 4] | 1,320 [1,169, 1,484] | 1,225 [1,106, 1,417] | 1,604 [1,338, 1,840] | 1,488 [1,342, 1,670] | 1,703 [1,348, 2,025] | 2,054 [1,184, 2,963] |
| Large jump | 928 [913, 943] | 2,162 [1,944, 2,390] | 2,417 [2,171, 2,663] | 2,228 [1,889, 2,625] | 2,675 [2,368, 3,041] | 2,999 [2,744, 3,228] | 3,442 [3,251, 3,627] |
| **Average** | 831 [784, 890] | 2,306 [2,077, 2,546] | 2,381 [2,182, 2,597] | 2,310 [2,104, 2,567] | 2,674 [2,499, 2,851] | 2,885 [2,717, 3,049] | 3,151 [2,850, 3,357] |
<!-- end -->

**Hopper, finished runs (%)**

<!-- table: hopper_finished -->
| Delay pattern | No compensation | Averaging | Averaging, short memory | Most likely age | Oldest age | Old side (ours) | True age |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jitter | 3 [0, 12] | 53 [33, 75] | 50 [27, 75] | 48 [28, 70] | 67 [50, 83] | 75 [58, 90] | 83 [63, 97] |
| Switching | 0 [0, 0] | 15 [5, 27] | 22 [8, 37] | 28 [17, 40] | 45 [23, 65] | 47 [25, 67] | 78 [50, 100] |
| Small jump | 0 [0, 0] | 52 [28, 78] | 55 [33, 78] | 37 [18, 57] | 58 [38, 78] | 70 [55, 83] | 80 [65, 92] |
| Drift | 0 [0, 0] | 48 [23, 75] | 43 [23, 65] | 25 [13, 40] | 32 [17, 47] | 57 [43, 70] | 78 [62, 92] |
| Long delay | 0 [0, 0] | 0 [0, 0] | 2 [0, 7] | 2 [0, 7] | 2 [0, 7] | 2 [0, 7] | 18 [0, 48] |
| Large jump | 0 [0, 0] | 10 [3, 18] | 18 [8, 30] | 8 [0, 25] | 18 [3, 33] | 43 [25, 62] | 83 [63, 100] |
| **Average** | 1 [0, 2] | 30 [18, 43] | 32 [21, 43] | 25 [16, 36] | 37 [25, 47] | 49 [38, 57] | 70 [56, 81] |
<!-- end -->

**Hopper, return with all five policies.** Fig. 3b uses this table. The most likely age has the long memory here, the same as
in Fig. 3a. Our rule is missing because two of the five policies were used to choose its parameters.

<!-- table: hopper_all_policies -->
| Delay pattern | No compensation | Averaging | Most likely age, long memory | Oldest age | True age |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jitter | 1,663 [1,404, 1,955] | 2,912 [2,641, 3,166] | 2,774 [2,500, 3,036] | 3,287 [3,077, 3,465] | 3,486 [3,310, 3,605] |
| Switching | 266 [197, 343] | 1,880 [1,691, 2,072] | 1,792 [1,593, 2,006] | 2,865 [2,640, 3,067] | 3,411 [3,139, 3,589] |
| Small jump | 1,029 [996, 1,068] | 3,069 [2,734, 3,374] | 2,727 [2,420, 3,026] | 3,206 [3,006, 3,379] | 3,449 [3,265, 3,589] |
| Drift | 1,328 [1,244, 1,440] | 2,930 [2,589, 3,232] | 2,785 [2,492, 3,048] | 2,805 [2,611, 2,984] | 3,444 [3,242, 3,602] |
| Long delay | 4 [4, 4] | 1,390 [1,213, 1,618] | 1,823 [1,510, 2,167] | 1,543 [1,412, 1,681] | 2,316 [1,674, 2,876] |
| Large jump | 924 [913, 936] | 2,196 [2,030, 2,356] | 2,179 [1,922, 2,445] | 2,609 [2,400, 2,856] | 3,517 [3,359, 3,636] |
| **Average** | 869 [813, 927] | 2,396 [2,204, 2,557] | 2,347 [2,135, 2,537] | 2,719 [2,586, 2,835] | 3,270 [3,036, 3,433] |
<!-- end -->

The oldest age, which ignores the estimate, beats both ordinary ways of using it:

<!-- table: crude_rule -->
| Compared with | Gain of the oldest age | Relative | Finished runs (points) |
| --- | ---: | ---: | ---: |
| Most likely age, long memory | +373 [+229, +532] | +15.9% | +12.2 [+4.5, +19.8] |
| Averaging | +323 [+185, +472] | +13.5% | +6.0 [−2.5, +15.2] |
<!-- end -->

**Walker2d, return**

<!-- table: walker2d -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) | True age |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jitter | 3,277 [2,700, 3,831] | 6,043 [5,994, 6,093] | 5,876 [5,736, 5,944] | 5,864 [5,737, 5,928] | 6,071 [5,982, 6,127] |
| Switching | 358 [211, 531] | 5,235 [4,937, 5,492] | 5,535 [5,253, 5,737] | 5,653 [5,451, 5,771] | 6,021 [5,838, 6,111] |
| Small jump | 1,126 [942, 1,302] | 5,749 [5,578, 5,873] | 5,535 [5,359, 5,689] | 5,771 [5,676, 5,844] | 6,004 [5,933, 6,059] |
| Drift | 2,040 [1,675, 2,405] | 5,923 [5,793, 6,000] | 5,587 [5,460, 5,665] | 5,629 [5,453, 5,737] | 6,030 [5,896, 6,112] |
| Long delay | −5 [−5, −4] | 1,066 [682, 1,414] | 1,073 [850, 1,307] | 1,368 [1,090, 1,670] | 2,159 [1,539, 2,830] |
| Large jump | 811 [660, 958] | 3,178 [2,715, 3,696] | 4,361 [4,061, 4,680] | 4,531 [4,189, 4,883] | 5,270 [4,935, 5,542] |
| **Average** | 1,268 [1,067, 1,461] | 4,532 [4,410, 4,653] | 4,661 [4,549, 4,783] | 4,803 [4,702, 4,921] | 5,259 [5,166, 5,356] |
<!-- end -->

**Walker2d, finished runs (%)**

<!-- table: walker2d_finished -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) | True age |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jitter | 51 [41, 61] | 99 [96, 100] | 99 [96, 100] | 99 [95, 100] | 99 [96, 100] |
| Switching | 0 [0, 0] | 80 [71, 88] | 94 [88, 99] | 92 [83, 99] | 99 [96, 100] |
| Small jump | 0 [0, 0] | 95 [89, 99] | 89 [79, 97] | 98 [94, 100] | 99 [95, 100] |
| Drift | 2 [0, 6] | 98 [94, 100] | 96 [90, 100] | 94 [87, 100] | 98 [94, 100] |
| Long delay | 0 [0, 0] | 1 [0, 4] | 1 [0, 4] | 2 [0, 6] | 4 [0, 12] |
| Large jump | 0 [0, 0] | 26 [13, 42] | 42 [30, 54] | 43 [29, 59] | 68 [56, 79] |
| **Average** | 9 [7, 11] | 67 [64, 69] | 70 [66, 74] | 71 [68, 75] | 78 [75, 80] |
<!-- end -->

**StackCube, time stacked (%)**

<!-- table: stackcube -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) | True age |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switching | 20.0 [13.4, 26.5] | 19.2 [12.6, 26.3] | 22.4 [15.8, 29.0] | 23.5 [17.1, 29.8] | 24.3 [16.9, 31.7] |
| Large jump | 0.5 [0.0, 2.0] | 18.4 [10.9, 26.1] | 17.7 [10.8, 24.7] | 21.7 [14.4, 28.8] | 20.5 [13.9, 27.3] |
| Drift | 14.9 [7.9, 22.2] | 23.3 [15.8, 31.0] | 21.6 [15.5, 28.1] | 21.9 [15.7, 28.3] | 23.7 [16.5, 31.1] |
| **Average** | 11.8 [7.7, 16.0] | 20.3 [14.7, 26.3] | 20.6 [15.3, 25.9] | 22.4 [17.0, 27.9] | 22.8 [16.5, 29.3] |
<!-- end -->

**StackCube, other measures**

<!-- table: stackcube_measures -->
| Measure | Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) | True age |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stacked at the end (% of runs) | Switching | 44.0 | 44.0 | 50.0 | 52.0 | 54.0 |
| Stacked at the end (% of runs) | Large jump | 2.0 | 44.0 | 42.0 | 50.0 | 44.0 |
| Stacked at the end (% of runs) | Drift | 32.0 | 54.0 | 52.0 | 48.0 | 54.0 |
| Stacked at least once (% of runs) | Switching | 58.0 | 48.0 | 56.0 | 58.0 | 56.0 |
| Stacked at least once (% of runs) | Large jump | 2.0 | 54.0 | 58.0 | 62.0 | 52.0 |
| Stacked at least once (% of runs) | Drift | 40.0 | 58.0 | 58.0 | 56.0 | 58.0 |
<!-- end -->

## 7. Recorded networks

The three 5G traces come from a [public dataset](https://doi.org/10.1007/978-3-031-85960-1_19). The two WiFi traces were
recorded by the authors and are not in this repository. Half of each round-trip time counts as the delay of an observation,
one control step stands for 50 ms, and delays are cut at 32 steps. A lost WiFi probe counts as a delay of 32 steps, and so does
a gap of one to five seconds in a 5G log. This matters only for the WiFi link to the internet, where 19% of the steps are
affected.

These tests use all five Hopper policies, including the two that were used to choose τ and α. Section 9 also gives the gains
without these two. They are slightly larger.

<!-- table: traces -->
| Network | Median delay (steps) | 95th percentile | Longest | No delay (%) | Overtaking (%) | Oldest age is exact (%) | Same age as our rule (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WiFi, gateway, as recorded | 0 | 0 | 3 | 99.6 | 0.0 | 100.0 | 100.0 |
| WiFi, internet, as recorded | 2 | 32 | 32 | 0.0 | 5.8 | 98.9 | 99.5 |
| 5G, T-Mobile, as recorded | 0 | 1 | 7 | 82.6 | 0.5 | 93.7 | 99.3 |
| 5G, AT&T, as recorded | 0 | 1 | 32 | 92.8 | 0.2 | 99.0 | 99.5 |
| 5G, Verizon, as recorded | 0 | 1 | 21 | 93.4 | 0.2 | 98.9 | 99.5 |
| WiFi, gateway, fourfold | 0 | 0 | 15 | 98.1 | 0.2 | 99.9 | 99.9 |
| WiFi, internet, fourfold | 9 | 32 | 32 | 0.0 | 5.5 | 98.4 | 99.1 |
| 5G, T-Mobile, fourfold | 2 | 7 | 29 | 0.0 | 8.6 | 90.9 | 95.5 |
| 5G, AT&T, fourfold | 2 | 4 | 32 | 0.2 | 2.5 | 95.8 | 98.3 |
| 5G, Verizon, fourfold | 2 | 4 | 32 | 0.8 | 1.3 | 96.8 | 98.8 |
<!-- end -->

**Return, delays as recorded**

<!-- table: networks_recorded -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) |
| --- | ---: | ---: | ---: | ---: |
| WiFi, gateway | 3,500 [3,364, 3,598] | 3,522 [3,401, 3,605] | 3,524 [3,403, 3,606] | 3,525 [3,404, 3,609] |
| WiFi, internet | 458 [340, 593] | 1,821 [1,579, 2,074] | 2,497 [2,206, 2,774] | 2,467 [2,151, 2,769] |
| 5G, T-Mobile | 2,270 [1,960, 2,577] | 2,759 [2,441, 3,048] | 3,385 [3,190, 3,530] | 3,382 [3,155, 3,546] |
| 5G, AT&T | 2,878 [2,631, 3,109] | 3,214 [3,018, 3,394] | 3,472 [3,273, 3,604] | 3,477 [3,289, 3,602] |
| 5G, Verizon | 2,780 [2,509, 3,042] | 3,155 [2,934, 3,350] | 3,458 [3,312, 3,570] | 3,355 [3,130, 3,526] |
| **Average** | 2,377 [2,251, 2,498] | 2,894 [2,753, 3,015] | 3,267 [3,124, 3,379] | 3,241 [3,064, 3,365] |
<!-- end -->

**Return, delays stretched fourfold**

<!-- table: networks_x4 -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) |
| --- | ---: | ---: | ---: | ---: |
| WiFi, gateway | 3,032 [2,815, 3,238] | 3,123 [2,916, 3,315] | 3,491 [3,338, 3,607] | 3,485 [3,328, 3,604] |
| WiFi, internet | 4 [4, 4] | 980 [864, 1,114] | 1,993 [1,484, 2,473] | 1,817 [1,408, 2,217] |
| 5G, T-Mobile | 272 [194, 364] | 1,903 [1,715, 2,104] | 2,757 [2,525, 3,005] | 3,019 [2,776, 3,271] |
| 5G, AT&T | 360 [275, 453] | 2,161 [1,927, 2,410] | 3,423 [3,290, 3,535] | 3,467 [3,298, 3,577] |
| 5G, Verizon | 372 [264, 492] | 2,110 [1,806, 2,425] | 3,329 [3,077, 3,536] | 3,163 [2,927, 3,382] |
| **Average** | 808 [767, 848] | 2,056 [1,934, 2,166] | 2,998 [2,823, 3,150] | 2,990 [2,821, 3,138] |
<!-- end -->

**Finished runs (%), delays as recorded**

<!-- table: networks_recorded_finished -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) |
| --- | ---: | ---: | ---: | ---: |
| WiFi, gateway | 90 [79, 98] | 91 [82, 98] | 92 [83, 99] | 92 [83, 99] |
| WiFi, internet | 0 [0, 0] | 21 [13, 30] | 45 [33, 57] | 48 [36, 60] |
| 5G, T-Mobile | 33 [20, 46] | 53 [36, 68] | 79 [66, 90] | 83 [67, 95] |
| 5G, AT&T | 66 [55, 76] | 76 [64, 86] | 88 [74, 97] | 89 [75, 99] |
| 5G, Verizon | 60 [46, 72] | 77 [65, 87] | 86 [72, 97] | 84 [69, 95] |
| **Average** | 50 [42, 56] | 64 [55, 71] | 78 [68, 86] | 79 [68, 87] |
<!-- end -->

**Finished runs (%), delays stretched fourfold**

<!-- table: networks_x4_finished -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) |
| --- | ---: | ---: | ---: | ---: |
| WiFi, gateway | 69 [57, 80] | 73 [62, 83] | 90 [78, 99] | 89 [78, 98] |
| WiFi, internet | 0 [0, 0] | 1 [0, 4] | 23 [6, 41] | 16 [3, 34] |
| 5G, T-Mobile | 0 [0, 0] | 15 [8, 23] | 43 [29, 59] | 58 [43, 74] |
| 5G, AT&T | 0 [0, 0] | 28 [19, 38] | 80 [67, 92] | 86 [75, 95] |
| 5G, Verizon | 0 [0, 0] | 25 [13, 38] | 77 [63, 90] | 72 [58, 85] |
| **Average** | 14 [11, 16] | 28 [23, 33] | 63 [54, 71] | 64 [56, 73] |
<!-- end -->

## 8. Second evaluation

This evaluation was planned after the first results on Walker2d were known. It uses new evaluation seeds and the policies 103
to 105. It adds averaging with the short memory and our rule with the computed α.

**Hopper, return**

<!-- table: second_hopper -->
| Delay pattern | Averaging | Averaging, short memory | Oldest age | Old side, computed α | Old side (ours) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switching | 1,738 [1,490, 2,002] | 1,819 [1,618, 2,036] | 2,572 [2,172, 2,977] | 2,323 [2,056, 2,614] | 2,799 [2,590, 3,003] |
| Drift | 3,103 [2,762, 3,472] | 3,146 [2,799, 3,543] | 2,985 [2,596, 3,367] | 3,161 [2,953, 3,353] | 2,954 [2,588, 3,377] |
| Long delay | 1,373 [1,267, 1,525] | 1,270 [1,165, 1,440] | 1,729 [1,513, 1,972] | 1,592 [1,358, 1,818] | 1,638 [1,388, 1,869] |
| Large jump | 2,591 [2,276, 2,919] | 2,774 [2,503, 3,065] | 2,706 [2,437, 2,997] | 2,848 [2,601, 3,074] | 2,922 [2,643, 3,158] |
| **Average** | 2,201 [2,037, 2,389] | 2,252 [2,097, 2,413] | 2,498 [2,267, 2,799] | 2,481 [2,344, 2,640] | 2,578 [2,416, 2,748] |
<!-- end -->

**Walker2d, return**

<!-- table: second_walker2d -->
| Delay pattern | Averaging | Averaging, short memory | Oldest age | Old side, computed α | Old side (ours) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switching | 5,068 [4,309, 5,720] | 5,498 [5,078, 5,802] | 5,590 [5,361, 5,745] | 5,452 [5,094, 5,701] | 5,727 [5,473, 5,846] |
| Drift | 5,936 [5,873, 5,993] | 5,935 [5,880, 6,006] | 5,551 [5,359, 5,666] | 5,770 [5,616, 5,886] | 5,749 [5,711, 5,785] |
| Long delay | 944 [742, 1,174] | 886 [652, 1,175] | 808 [644, 1,022] | 1,124 [832, 1,496] | 1,288 [943, 1,686] |
| Large jump | 3,320 [2,762, 3,883] | 4,359 [3,554, 4,995] | 4,362 [3,822, 4,914] | 4,327 [3,518, 5,013] | 4,636 [4,226, 5,021] |
| **Average** | 3,817 [3,587, 4,046] | 4,170 [3,890, 4,394] | 4,078 [3,934, 4,216] | 4,168 [3,897, 4,439] | 4,350 [4,230, 4,465] |
<!-- end -->

**StackCube, time stacked (%)**

<!-- table: second_stackcube -->
| Delay pattern | Averaging | Averaging, short memory | Oldest age | Old side, computed α | Old side (ours) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Switching | 35.1 [29.0, 40.8] | 36.9 [30.5, 42.7] | 35.9 [29.4, 42.0] | 33.6 [26.1, 40.3] | 35.9 [29.4, 41.9] |
| Large jump | 14.8 [9.6, 20.2] | 18.1 [12.3, 23.9] | 32.0 [25.5, 38.1] | 27.8 [21.0, 34.0] | 33.3 [27.6, 38.8] |
| Drift | 39.9 [35.1, 44.4] | 40.2 [35.3, 44.5] | 32.9 [27.1, 38.6] | 37.5 [31.7, 42.6] | 35.1 [29.7, 40.1] |
| **Average** | 30.0 [26.2, 33.6] | 31.7 [27.7, 35.5] | 33.6 [28.7, 38.3] | 33.0 [28.0, 37.7] | 34.8 [30.1, 39.1] |
<!-- end -->

## 9. All gains with intervals

Mean paired gain of our rule (α = 0.90), averaged over the delay patterns of the test. "Relative" compares the two means.

<!-- table: gains -->
| Test | Compared with | Gain of our rule | Relative | Finished runs (points) |
| --- | --- | ---: | ---: | ---: |
| Hopper | No compensation | +2,055 [+1,896, +2,194] | +247.4% | +48.3 [+38.3, +56.7] |
| Hopper | Averaging | +579 [+373, +788] | +25.1% | +19.2 [+6.1, +34.4] |
| Hopper | Oldest age | +211 [+137, +289] | +7.9% | +11.9 [+5.3, +18.3] |
| Hopper | Averaging, short memory | +505 [+339, +677] | +21.2% | +17.2 [+5.8, +30.8] |
| Hopper | Most likely age | +575 [+396, +759] | +24.9% | +24.2 [+14.4, +34.7] |
| Walker2d | No compensation | +3,535 [+3,334, +3,748] | +278.8% | +62.5 [+58.5, +66.8] |
| Walker2d | Averaging | +271 [+99, +436] | +6.0% | +4.8 [−0.3, +10.2] |
| Walker2d | Oldest age | +142 [+45, +241] | +3.0% | +1.2 [−2.0, +4.3] |
| StackCube (points) | No compensation | +10.59 [+3.81, +17.26] | +89.8% | – |
| StackCube (points) | Averaging | +2.06 [−2.50, +6.53] | +10.1% | – |
| StackCube (points) | Oldest age | +1.81 [+0.19, +3.57] | +8.8% | – |
| Hopper, recorded networks | No compensation | +864 [+752, +978] | +36.4% | +29.4 [+24.2, +34.0] |
| Hopper, recorded networks | Averaging | +347 [+255, +452] | +12.0% | +15.6 [+10.0, +21.6] |
| Hopper, recorded networks | Oldest age | −26 [−80, +25] | −0.8% | +1.2 [−2.0, +4.8] |
| Hopper, networks stretched fourfold | No compensation | +2,182 [+2,010, +2,340] | +270.1% | +50.4 [+42.6, +58.2] |
| Hopper, networks stretched fourfold | Averaging | +935 [+817, +1,046] | +45.5% | +35.8 [+28.8, +42.4] |
| Hopper, networks stretched fourfold | Oldest age | −8 [−63, +43] | −0.3% | +1.6 [−1.4, +4.8] |
| Hopper, recorded networks, policies 103–105 | No compensation | +871 [+715, +1,029] | +37.6% | +29.0 [+21.7, +35.7] |
| Hopper, recorded networks, policies 103–105 | Averaging | +358 [+223, +507] | +12.6% | +16.3 [+8.0, +24.7] |
| Hopper, recorded networks, policies 103–105 | Oldest age | −25 [−108, +53] | −0.8% | +1.3 [−2.3, +5.7] |
| Hopper, networks stretched fourfold, policies 103–105 | No compensation | +2,136 [+1,907, +2,358] | +266.6% | +49.7 [+39.7, +60.7] |
| Hopper, networks stretched fourfold, policies 103–105 | Averaging | +928 [+780, +1,070] | +46.1% | +36.0 [+27.7, +44.0] |
| Hopper, networks stretched fourfold, policies 103–105 | Oldest age | +4 [−63, +68] | +0.1% | +1.7 [−2.0, +5.7] |
| Hopper, second evaluation | Averaging | +377 [+242, +514] | +17.1% | +7.5 [−2.9, +16.3] |
| Hopper, second evaluation | Averaging, short memory | +326 [+209, +439] | +14.5% | +6.7 [−5.0, +17.5] |
| Hopper, second evaluation | Oldest age | +80 [−71, +243] | +3.2% | +6.7 [−5.8, +17.9] |
| Hopper, second evaluation | Old side, computed α | +97 [−13, +210] | +3.9% | +5.0 [−3.8, +12.9] |
| Walker2d, second evaluation | Averaging | +533 [+304, +784] | +14.0% | +12.5 [+7.1, +17.9] |
| Walker2d, second evaluation | Averaging, short memory | +180 [−91, +504] | +4.3% | +3.3 [−5.8, +14.6] |
| Walker2d, second evaluation | Oldest age | +272 [+86, +455] | +6.7% | +5.4 [−2.5, +13.8] |
| Walker2d, second evaluation | Old side, computed α | +182 [−80, +453] | +4.4% | +6.3 [+0.4, +12.1] |
| StackCube, second evaluation (points) | Averaging | +4.82 [+1.65, +7.95] | +16.1% | – |
| StackCube, second evaluation (points) | Averaging, short memory | +3.06 [−0.40, +6.54] | +9.6% | – |
| StackCube, second evaluation (points) | Oldest age | +1.19 [−0.47, +2.90] | +3.6% | – |
| StackCube, second evaluation (points) | Old side, computed α | +1.81 [−2.04, +5.61] | +5.5% | – |
<!-- end -->

## 10. What a wrong age costs, and the α that follows

The controller is told the true age plus a fixed error. This table is behind Fig. 3c. It averages constant 2-step delays and
drift for Hopper, and constant delays of 2 and 4 steps for Walker2d. An age cannot be negative. Under drift, which starts with
short delays, 53% of the steps with an error of −1 and 56% of the steps with an error of −2 therefore had no error at all, so
the table rather understates what an age that is too new costs.

<!-- table: wrong_age -->
| Robot | Measure | 2 too new | 1 too new | exact | 1 too old | 2 too old |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Hopper | Return | 986 [826, 1,163] | 1,520 [1,387, 1,657] | 3,597 [3,548, 3,625] | 3,079 [2,863, 3,272] | 1,517 [1,359, 1,678] |
| Hopper | Finished (%) | 0 [0, 0] | 3 [0, 8] | 95 [89, 100] | 66 [51, 81] | 1 [0, 5] |
| Walker2d | Return | – | 2,630 [1,918, 3,424] | 6,054 [5,977, 6,113] | 4,150 [3,211, 5,003] | – |
| Walker2d | Finished (%) | – | 21 [13, 31] | 99 [95, 100] | 61 [26, 94] | – |
<!-- end -->

For the computed α, all robots were run with constant delays of 2 and 4 steps and with an error of −1, 0 and +1. The cost of
a mistake is the drop in performance from the exact age. Then α = cost of too new / (cost of too new + cost of too old),
rounded to 0.05. The last three columns compare our rule at this α with other rules in the second evaluation. A positive
value favors the computed α. StackCube is in percentage points, the others are in return.

<!-- table: calibration -->
| Robot | Cost of one step too new | Cost of one step too old | Computed α | Against α = 0.90 | Against averaging | Against the oldest age |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hopper | 2,324 | 820 | 0.75 | −97 [−210, +13] | +279 [+146, +411] | −17 [−213, +158] |
| Walker2d | 3,424 | 1,904 | 0.65 | −182 [−453, +80] | +351 [+120, +561] | +91 [−156, +398] |
| StackCube | 13.54 | 13.06 | 0.50 | −1.81 [−5.61, +2.04] | +3.01 [+0.19, +5.95] | −0.62 [−4.83, +3.78] |
| HalfCheetah | 283 | 385 | 0.40 | +622 [+485, +762] | +177 [+28, +331] | +609 [+451, +765] |
<!-- end -->

- On Hopper, Walker2d and StackCube, the computed α beats averaging, and the intervals against α = 0.90 include zero.
- Compared with averaging at the *same short memory*, the computed α is better on Hopper (+228 [+124, +334]) and about equal
  on Walker2d (−1 [−431, +529]) and StackCube (+1.2 [−1.5, +4.2] points).
- On HalfCheetah, whose runs do not end in a fall, an age that is too old costs more than one that is too new, and the computed α
  is far better than 0.90 (Section 13).

## 11. The estimator

**How often the age is exact** (Hopper patterns, τ = 48, new observations from step 200 on, 20 replays). This table is behind
Fig. 3a.

<!-- table: exact_age -->
| Delay pattern | Most likely age: exact (%) | too new (%) | too old (%) | Oldest age: exact (%) | too new (%) | too old (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jitter | 87.0 | 13.0 | 0.0 | 67.7 | 0.0 | 32.3 |
| Switching | 74.5 | 24.6 | 0.9 | 62.9 | 0.0 | 37.1 |
| Small jump | 66.6 | 9.7 | 23.6 | 53.7 | 0.0 | 46.3 |
| Drift | 71.3 | 21.1 | 7.6 | 41.8 | 0.0 | 58.2 |
| Long delay | 77.3 | 0.4 | 22.3 | 41.9 | 0.0 | 58.1 |
| Large jump | 72.0 | 7.2 | 20.9 | 47.8 | 0.0 | 52.2 |
| **Average** | 74.8 | 12.7 | 12.5 | 52.7 | 0.0 | 47.3 |
<!-- end -->

**Memory length.** Share of new observations whose most likely age is exact (%). A short memory costs little when the delays
are stable and helps a lot after a jump.

<!-- table: memory -->
| Delay pattern | τ = 8 | τ = 12 | τ = 24 | τ = 48 |
| --- | ---: | ---: | ---: | ---: |
| Jitter | 86 | 87 | 88 | 88 |
| Large jump, first 60 steps after the jump | 72 | 67 | 56 | 36 |
<!-- end -->

**Packets without an acknowledgement.** Averaging on Hopper with and without the evidence from packets that have not been
acknowledged yet (all five policies).

<!-- table: missing_acknowledgements -->
| Delay pattern | Gain in return |
| --- | ---: |
| No delay | +0 [+0, +0] |
| Constant, 1 step | +106 [−69, +333] |
| Constant, 2 steps | −7 [−127, +112] |
| Constant, 4 steps | +56 [−119, +244] |
| Constant, 8 steps | +51 [−64, +169] |
| Constant, 16 steps | +36 [−47, +180] |
| Jitter | −53 [−259, +127] |
| Switching | +26 [−100, +146] |
| Small jump | −25 [−230, +146] |
| Drift | +59 [−84, +189] |
| Long delay | +2 [−124, +110] |
| Large jump | +16 [−116, +135] |
<!-- end -->

## 12. Criteria fixed before the runs

Each study had criteria that were written down before its runs. "Better" means that the 95% interval lies above zero. "Clearly
worse" means that the whole interval lies below a margin of about 3% of the performance without delay (3 points on StackCube).
The four hard patterns are switching, drift, long delay and large jump. Not every criterion was met.

| Test | Criterion | Outcome |
| --- | --- | --- |
| Hopper, main | Better than the oldest age under at least two of the four hard patterns, and clearly worse under none of the twelve | Met: drift and large jump |
| Hopper, main | Better than averaging under at least three of the four | Met: switching, long delay and large jump |
| Hopper, five policies | Most likely age better than averaging with the same memory (τ = 48) under a constant 8-step delay and long delay | Met |
| Walker2d, main | Better than the oldest age under at least two of the four | **Not met**: long delay only |
| Walker2d, main | Better than averaging under at least three of the four | **Not met**: switching and large jump |
| StackCube, main | Better than the oldest age under at least two of the three | **Not met**: large jump only |
| StackCube, main | Better than averaging under at least two of the three | **Not met**: none |
| Recorded networks | Better than no compensation, better than averaging at fourfold delay, clearly worse than the oldest age on no network | Met |
| HalfCheetah | Gain over the oldest age smaller than on Hopper and Walker2d | Met |
| Second evaluation, Hopper | Computed α not worse than 0.90 by more than 101 points | **Not met**: −97 [−210, +13] |
| Second evaluation, Walker2d | Computed α better than averaging | Met |
| Second evaluation, StackCube | Computed α better than averaging and not worse than 0.90 by more than 3 points | **Not met**: the first part holds, but −1.8 [−5.6, +2.0] points against 0.90 |
| Second evaluation, StackCube | Computed α better than 0.90 | **Not met** |
| Second evaluation, HalfCheetah | Computed α better than 0.90 and not significantly worse than averaging | Met |

No study found a pattern under which our rule was clearly worse than the oldest age. The decisions are in the `decision.json`
files under [`results/revision`](../results/revision), and the plans are in [`docs/revision/notes`](revision/notes) (in
Chinese).

## 13. Further tasks

**HalfCheetah** is a running robot whose runs do not end in a fall. Reacting late is not the more expensive mistake there, so
there is no reason to lean to the old side, and α = 0.90 does not help. The first table shows the return with α = 0.90 (five
policies, 20 runs each). All rules stay far below the return without delay.

<!-- table: halfcheetah -->
| Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) | True age |
| --- | ---: | ---: | ---: | ---: | ---: |
| No delay | 10,620 | 10,620 | 10,620 | 10,620 | 10,620 |
| Switching | −316 | 20 | −59 | −108 | 1,569 |
| Drift | −205 | 1,016 | 44 | 260 | 4,422 |
| Long delay | −396 | −341 | −374 | −370 | −373 |
| Large jump | −195 | 513 | −20 | 60 | 2,822 |
<!-- end -->

The costs of the two mistakes predict this: they give α = 0.40 (Section 10). In the second evaluation, our rule with this value
gains 622 [485, 762] over α = 0.90 and 177 [28, 331] over averaging. For a robot of this kind, use the computed α.

**PickCube** is too easy to tell the rules apart (two policies, 20 runs each).

<!-- table: pickcube -->
| Delay pattern | Measure | No compensation | Averaging | Oldest age | True age |
| --- | --- | ---: | ---: | ---: | ---: |
| No delay | Succeeded at least once (%) | 100.0 | 100.0 | 100.0 | 100.0 |
| Switching | Succeeded at least once (%) | 97.5 | 97.5 | 97.5 | 100.0 |
| Switching | Time in success (%) | 22.9 | 26.4 | 27.2 | 27.1 |
| Large jump | Succeeded at least once (%) | 17.5 | 97.5 | 100.0 | 100.0 |
| Large jump | Time in success after the jump (%) | 4.1 | 27.2 | 36.0 | 36.3 |
<!-- end -->

## 14. Runtime

Time of one decision in milliseconds, median / 95th percentile, on an NVIDIA T4 GPU. On StackCube, only every eighth step runs
the diffusion policy, so the 95th percentile shows a planning step and the median a step without planning.

<!-- table: runtime -->
| Robot | Delay pattern | No compensation | Averaging | Oldest age | Old side (ours) |
| --- | --- | ---: | ---: | ---: | ---: |
| Walker2d | No delay | 0.5 / 0.6 | 1.3 / 2.1 | 0.6 / 0.9 | 1.3 / 2.1 |
| Walker2d | Switching | 0.4 / 0.6 | 3.4 / 10.3 | 2.6 / 8.8 | 3.4 / 10.0 |
| Walker2d | Drift | 0.5 / 0.7 | 4.4 / 9.6 | 3.4 / 8.4 | 4.3 / 9.1 |
| Walker2d | Long delay | 0.4 / 0.5 | 16.3 / 25.5 | 14.8 / 22.6 | 15.8 / 24.4 |
| Walker2d | Large jump | 0.4 / 0.6 | 8.4 / 16.9 | 10.2 / 16.6 | 11.0 / 18.0 |
| StackCube | No delay | 0.0 / 768.7 | – | – | 0.8 / 779.2 |
| StackCube | Switching | 0.0 / 800.4 | 2.9 / 791.8 | 2.5 / 772.3 | 2.9 / 772.7 |
| StackCube | Large jump | 0.0 / 812.2 | 9.8 / 791.6 | 8.9 / 809.1 | 9.5 / 791.9 |
| StackCube | Drift | 0.0 / 826.4 | 4.4 / 800.4 | 3.7 / 796.9 | 4.3 / 788.2 |
<!-- end -->

## 15. Open points

- On StackCube, a constant delay of 4 steps gives a *higher* score than no delay (27.9% against 21.8% of the time stacked, a
  difference of 6.1 [1.0, 11.7] points on the same starting states). We have not found the reason. Compare rules within a row
  and do not read the score without delay as an upper limit.
- The starting states differ between tests, and StackCube scores depend strongly on them. Do not compare scores between the
  main comparison and the second evaluation.
- The computed α rests on errors of a single step under constant delays. Larger errors under random delays may cost more, in
  particular on the new side.

## 16. Rebuilding tables and figures

```bash
python scripts/revision/write_experiment_details.py          # tables on this page
python scripts/revision/write_experiment_details.py --check  # only check them
python paper/figures/src/make_data_figures.py                # Figs. 3 to 7 from paper/figures/source_tables
python paper/figures/src/prepare_figure_data.py              # source tables that need no archived runs
```

The remaining source tables need the archived runs and the recorded delays, which are not in this repository.
[`prepare_figure_data.py`](../paper/figures/src/prepare_figure_data.py) describes the folders it expects and compares every
mean with the published tables. Training and evaluation are described in [`REPRODUCING.md`](REPRODUCING.md).
