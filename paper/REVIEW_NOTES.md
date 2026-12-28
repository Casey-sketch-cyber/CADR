# Review Notes & Verification Dossier (AJSE LaTeX Manuscript)

> **Purpose**: Companion working notes kept outside `paper/manuscript.tex` per `paperwrite` (`SKILL.md` §9 & §11) for Claude's formal review and figure production. Do **not** submit this file to the journal.

- **Target journal**: *Arabian Journal for Science and Engineering* (AJSE, Springer, Journal ID `13369`, SCIE hybrid/subscription track)
- **Official template installed**: Springer Nature LaTeX Authoring Template v12 (`paper/sn-jnl.cls`, Version 3.1 Dec 2024; `paper/sn-mathphys-num.bst`)
- **Authoritative manuscript**: `paper/manuscript.tex` (single self-contained `.tex` file, no `\input`, `\documentclass[pdflatex,iicol,sn-mathphys-num]{sn-jnl}`)
- **Bibliography**: `paper/references.bib` (37 entries checked with limitations below, all 37 cited in `paper/manuscript.tex`)

---

## 1. Proof and evidence checks (2026-12-17, updated 2026-12-24)

### 1.1 AJSE and rendered proof

The [AJSE guide](https://link.springer.com/journal/13369/submission-guidelines) recommends two columns and an abstract of 150–250 words. The abstract has 249 words and the paper has five keywords. See `docs/PAPER_STORY.md` §0 for the full checklist and unresolved requirements. The committed class and style blobs match the [official v12 ZIP](https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12) byte for byte. The class retains CR-only endings. A Windows checkout can expand LF in the BST.

| Test (2026-12-24) | Result |
|---|---|
| Tectonic 0.15.0 (XeTeX, integrated BibTeX), isolated build | 27 pages, 0 errors, 0 undefined citations or references, 0 overfull boxes |
| Main floats | Fig. 1 p. 3, Fig. 2 p. 5, Fig. 3 p. 10, Table 1 p. 11, Fig. 4 p. 12, Figs. 5 and 6 p. 13, Table 2 and Fig. 7 p. 14, Table 3 and Fig. 8 p. 16, Table 4 p. 17 |
| Appendix tables | A1–A2 p. 19, B1–B4 pp. 20–23, C1–C2 p. 24. B1, B2 and B4 rotate. |
| Bibliography | 37 entries, all cited |
| Not run | A local pdfLaTeX build |

### 1.2 Readability

Adapted the paperwrite §8 sentence count to a clean prose export. Removed floats, headings, citations, reference numbers, display equations, declarations and TeX commands. Counted whitespace tokens, retained simple inline numbers and represented other inline math by one token. Labels count named abbreviations such as UQ, MAP, OOD and Post-Avg. The results are diagnostic and depend on sentence splitting.

| Section | Words | Sentences | Mean | Max | >35 | Numbers/100 | Labels/100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Abstract | 249 | 12 | 20.8 | 33 | 0.0% | 1.6 | 0.0 |
| 1 | 644 | 37 | 17.4 | 30 | 0.0% | 0.6 | 0.0 |
| 2 | 409 | 21 | 19.5 | 35 | 0.0% | 0.0 | 0.0 |
| 3 | 1996 | 121 | 16.5 | 46 | 0.8% | 1.6 | 0.4 |
| 4 | 2204 | 131 | 16.8 | 35 | 0.0% | 6.8 | 0.0 |
| 5 | 624 | 32 | 19.5 | 31 | 0.0% | 0.5 | 0.0 |
| 6 | 160 | 7 | 22.9 | 28 | 0.0% | 1.2 | 0.0 |
| Appendices | 511 | 22 | 23.2 | 57 | 22.7% | 7.8 | 0.4 |

Measured on 2026-12-24. One main-text sentence exceeds 35 words (trace discretization, 46 words). The appendices keep long sentences because they list settings.

### 1.3 Bibliographic evidence

Checked 22 original DOI records against Crossref and 15 arXiv records (two overlaps). Used published versions for differences in author order, names or title, including [Bouteiller](https://dblp.org/rec/conf/iclr/BouteillerRBPB21.html), RSS 2023/2025 and [Zhan](https://proceedings.iclr.cc/paper_files/paper/2026/hash/da1131a86ac3c70e0b7cae89c3d4df22-Abstract-Conference.html). Checked [Karamzade 2024](https://dblp.org/rec/conf/rlc/Karamzade0KF24.html), [L4DC 2026](https://proceedings.mlr.press/v331/karamzade26a.html) and [IQL](https://openreview.net/forum?id=68n2s9ZJWF8). Added volumes and pages for [Wu](https://proceedings.mlr.press/v267/wu25ag.html), [Wikman](https://proceedings.mlr.press/v306/wikman26a.html) and [Black](https://proceedings.neurips.cc/paper_files/paper/2025/hash/300ccb2187dedd4edcc07f7e76d8e553-Abstract-Conference.html), including the NeurIPS DOI. PAM now prints Springer, Cham. Five miscellaneous entries now show arXiv links.

[Holm](https://www.jstor.org/stable/i412579) was checked against the issue contents. [Smith 1957](https://scispace.com/papers/closer-control-of-loops-with-dead-time-15zeldgtua) has secondary support only. No DOI was established for either. No pagination or DOI was inferred for records without those fields. Confirm acceptance or obtain editorial guidance for Georges, Lee, Mednikov, Wafi and Younis, currently cited as preprints.

### 1.4 Numerical checks against a408a44

- Re-ran `scripts/revision/age_posterior_check.py` with seed 0. Each distribution uses 200,000 steps including initialization. All five A1 pairs match. Lines 194 and 303 describe the selected long-delay rows. Other printed bounds include legacy TV 0 and 0.206, so the range does not cover every bound.
- The three local 5G CSV hashes match `E5/plan/manifest.json`. The AT&T inferred outage starts 1,000 ms after the preceding sample. The design note `gemini_e4e5_design.md` line 219 and converter lines 164, 250–251 specify (1,000, 5,000] ms. The manifest confirms half RTT, 50 ms and scales 1 and 4. No original converter invocation was retained in E5. Failed WiFi pings also map to the maximum delay (`src/dt_corl_delay/wifi_traces.py` line 83), and the manuscript now says so.
- Checked T6 paired returns and PickCube, P2a hit rates, E1 offsets, E3 absolute, paired and decomposition rows, E4 pooled, paired and timing rows, E5 scaled contrasts, E6 calibration and held-out results and StackCube v2 main and calibration results. The six E3 oracle-gap fractions span 34.10%–69.57%. The calibrated HalfCheetah gain rounds to 621.7 and the StackCube oracle difference to 0.44 pp.
- **All result tables (2026-12-23).** `tests/test_paper_tables.py` compares every number in Tables 1–4, A2, B1–B4, C1 and C2 with the result files. No mismatch. Table A1 comes from the simulation script named above. The numbers in the running text that appear in no table were traced to their files by hand.
- **Fig. 2 (2026-12-24).** The delays are made up. The ages and ranges come from running them through the project's delay channel and age rules, and a test compares the caption with that table.
- **Episode paragraph and Fig. 6 (2026-12-23).** `tests/test_paper_figure_data.py` recomputes the case selection, checks that the archived returns behind it average to the published means, and ties each age, count and fall step in the text to the trace. Deliberate changes to these numbers make it fail.
- **Walker2d timing scope (resolved).** The runtime sentence now names the four priority Walker2d scenarios. Over those, `E4/timing.csv` gives UQ 3.40–15.78 ms and Post-Avg 3.45–16.27 ms. Including IID in-support would lower the minima to 3.09 and 3.17 ms. Table C2 now shows all four priority scenarios.

### 1.5 Second review (Claude, 2026-12-23)

The first review checked numbers and format. This one asked whether each claim is as strong as its evidence. The table compares `paper/manuscript.tex` at 8f700fb with the current text.

| # | At 8f700fb | Now |
|---|---|---|
| 1 | The abstract and §1 said that sharper inference with averaging "degrades control" and scores "far worse", without limits. The test covers Hopper, where averaging is clearly worse than In-Order in 3 of 6 stochastic regimes and clearly better in none. | The abstract, §1 and §4.1 name the task and give these counts. |
| 2 | §3.5 named Rüger tests but not how many scenarios had to pass, and gave one margin for all locomotion studies. | §3.5 gives the required counts and the margin of each study. |
| 3 | For Walker2d and StackCube, §4.3 said the criteria were "not met on every stress regime" and called the verdict "safe parity". Neither task met either superiority criterion. | §4.3 opens with this and gives the counts: Walker2d 1 of 4 against In-Order (2 needed) and 2 of 4 against Post-Avg (3 needed), StackCube 1 of 3 and 0 of 3 (2 needed). The heading says "partly". |
| 4 | "Safe parity" and "matches in-order arrival safely" read a passed harm check as equivalence. | §3.5 says that passing does not show equivalence. Pooled intervals are given instead. |
| 5 | On measured traces only the average against In-Order was discussed. At 4× two traces have negative point estimates (−176.1 and −165.3). | §4.3 reports the split. Table B4 has intervals against In-Order. |
| 6 | §4.1 showed only the two scenarios of the prespecified test, where the posterior mode helps. Over all 12 it is clearly better in 3 and clearly worse in 2. | §4.1 says the mode is not a general remedy. Table 1 shows both adverse rows. |
| 7 | §4.2 ended with "Every component is therefore necessary". Fast forgetting alone lowers mean fixed-delay return by 588.5 points, and on the selection seeds it adds little once α = 0.90. | §4.2 says which change carries the gain under fixed and under stochastic delays. |
| 8 | HalfCheetah gains were discussed without absolute levels: 2,109.9 of 10,620.0 with the true age, 475.5 of 9,845.8 for the calibrated controller. | §4.3, §4.4 and §5.4 give them. The result shows which way to move α, not a working controller. |
| 9 | The cost-ratio check was called "zero-tuning". Its settings are choices, and lowering α helped on HalfCheetah only. | §3.4 says the settings were fixed before the runs. The abstract, §4.4 and §6 say that the other three tasks did not improve. |
| 10 | §5.3 cited the StackCube comparison that favours the method (+4.82 pp) and left out the inconclusive five-seed one (+2.06 pp [−2.50, 6.53]). | Both are mentioned. |
| 11 | StackCube occupancy at fixed delay 4 exceeds zero delay by 6.09 pp [0.96, 11.68]. The table showed this without comment. | Table B3 note states it as unexplained. |
| 12 | Trace replay equates one environment step with 50 ms, whatever the simulator step. This was not stated. | Stated in §3.5. |
| 13 | The ethics statement called all traces public. The two WiFi traces are the authors' own recordings. | Corrected. How to obtain them is an author item. |
| 14 | The runtime sentence covers four Walker2d scenarios, but Table C2 listed three. | Drifting delay added. |
| 15 | Appendix C mentioned Holm checks "where applicable". | It now says the correction applies to the Walker2d test against In-Order, which failed with and without it. |
| 16 | Proposition 1 assumes independent delays, but delays under Markov switching are correlated. This was not discussed. | §3.2 says that the posterior is then an approximation. |
| 17 | Two limitations were missing: only three held-out training seeds, and no comparison with methods that retrain the policy. | Added to §5.4. |

## 2. Chinese Outline & Paragraph Flow Map (`Opening Link → Closing Takeaway`)

- **Section 1（引言，5 段 + 3 条贡献）**
  - P1：云端/边缘策略卸载引入无时间戳非平稳时延 → 重训不现实，需冻结策略推理期包装器。
  - P2：现有延迟 RL 需重训或已知时延，经典无时间戳滤波沿用后验平均 → 作用在冻结非线性策略上出现“推得更准、控得更差”悖论。
  - P3：机理诊断锁定三耦合诱因（动作平均、非对称代价、慢遗忘滞后）→ 衔接经典 Smith 预估器但指出尚未形成隐藏年龄冻结策略贝叶斯决策规则。
  - P4：提出快遗忘离散风险率后验 + 单年龄上分位数决策（Fig. 1）→ 按构造无时延旁路、$\alpha=1$ 统一按顺序到达、关联局部代价比 $\hat{\alpha}$。
  - P5：概述 4 任务、2 策略架构、5 条实测无线轨迹验证与 3 条可验证贡献。
- **Section 2（相关工作，3 小节）**
  - §2.1 延迟感知 RL：聚焦重训或已知时延 → 与本文冻结策略 + 隐藏非平稳年龄边界切分。
  - §2.2 冻结策略推理期补偿：聚焦已知推理延迟/固定死区/带时间戳流 → 与本文无时间戳非平稳年龄和后验平均失效诊断切分。
  - §2.3 死区失配、无时间戳滤波与决策论：承接 Smith 预估器非对称性、LQG 均值最优边界、右删失估计与 Gneiting 分位数最优性 → 明确本文为推广与实证确立而非宣称“首次”。
- **Section 3（问题建模与方法，5 小节 + Prop. 1 + Alg. 1）**
  - §3.1 因果接口（Eq. 1–3, Fig. 2）：无变化知精确年龄，有变化得可行上界 $K_t$；自然导出无时延确知为 0 与按顺序到达基线。
  - §3.2 快遗忘右删失估计与精确离散风险率后验（Eq. 4–6, Prop. 1）：证明存活因子相消为可行支撑截断，同时揭示慢遗忘在突变后制造低估偏置的数学机理。
  - §3.3 单年龄非对称上分位数决策（Eq. 7–9, Alg. 1）：由 Gneiting 损失导出 $\alpha^* = c_{\text{under}}/(c_{\text{under}}+c_{\text{over}})$；明确无时延旁路、5 成员增量动力学展开、IQL 成员动作平均与 DP 成员状态平均 + 8 步分块队列。
  - §3.4 局部代价比校准协议（Eq. 10–11）：独立校准种子、固定内点时延 $s \in \{2, 4\}$、首包后 $\pm 1$ 扰动（0% 截断）、零自由度映射至 0.05 格点。
  - §3.5 平台、基线与统计口径：4 任务、5 条实测轨迹、6 方法统一命名、Tesla T4 配对评测、10,000 次层次 bootstrap、选参/留出种子严格隔离、如实披露后续校准研究及 $+10^7$ 平移评测种子。
- **Section 4（实验与结果，4 结论式小节，每节由上一节答案自然引出问题）**
  - §4.1 精确后验为何在闭环失效（Fig. 3–4, Table 1）：先呈现剪刀差与右删失无独立增益 → 逐项隔离 M1 动作平均、M2 $\pm 1/\pm 2$ 代价不对称、M3 遗忘惯性 → 末尾用部署态 OOD 误差放大 13–21× 解释与真实年龄上界的剩余差距（不做单向因果断言）。
  - §4.2 留出运动策略上验证全组件（Fig. 5–6, Table 2, Table B1）：选参种子锁定 $(\tau=12,\alpha=0.90)$ → 留出主结果满足两条预设优效标准（点估计补回 34%–70% oracle 差距）→ 逐项消融说明固定时延靠单年龄、随机时延靠上分位数，快遗忘单独作用有限 → 用一个按固定规则选出的回合展示三种规则的年龄误差与摔倒过程，并给出 60 对回合的胜负次数。
  - §4.3 实测 5G/WiFi 与跨任务零调参迁移及边界（Fig. 7, Table 3, Tables B2–B4, C1–C2）：实测无线轨迹满足三条预设标准，但对按顺序到达只是平均持平、逐条有正有负 → Walker2d 与 DP StackCube 未达到预设优效标准，合并差值为正 → HalfCheetah 上固定 0.90 不如平均法（−341.6），且所有方法绝对回报都低→ 简报毫秒级 T4 耗时与 PickCube 天花板核验。
  - §4.4 局部代价比校准与留出扭转（Fig. 8, Table 4）：明确交代后续研究防泄漏设计 → 4 任务排序符合预测（$0.40 < 0.50 < 0.65 < 0.75$）→ HalfCheetah 留出扭转 +621.7 且反超平均法 +176.9 → 其余三任务相对 0.90 点估计为负、未确立非劣性，因此只作为诊断手段，并注明原因解释尚未检验。
- **Section 5（讨论与局限，4 小节）**
  - §5.1 核心认知收束 → §5.2 相对经典控制与延迟 RL 定位 → §5.3 两步工程部署指引 → §5.4 五条边界（局部线性校准局限、相对按顺序到达空间、仿真与无损 1 步 ACK 假设及 3 个留出种子、OOD 状态动力学误差、未与重训类方法比较）。
- **Section 6（结论，1 精炼段）** + **Declarations（8 项完整）** + **Appendices A–C（8 张附录表）**。

---

## 3. Adversarial Self-Review (`SKILL.md` §9)

### 1. Contribution
- **What new knowledge do readers gain?** Hidden-age delay compensation for frozen nonlinear policies is governed by asymmetric decision loss rather than posterior calibration alone; eliminating cross-age action averaging and biasing single-age selection to a cost-aligned upper quantile resolves the inference–control paradox. *Status*: **Supported** (`results/revision/T6`, `E1`, `E3`, `E6`).
- **Is the failure meaningful and non-trivial?** Yes: replacing the unconditional-CDF approximation with an exact discrete-hazard posterior cuts TV error to $\le 0.003$ and beats in-order arrival on exact-age accuracy by +12 to +35 pp, yet averaging over it still loses up to 985.5 return points to in-order arrival on Hopper. *Status*: **Supported**.
- **Is the idea non-obvious, and what novelty type is claimed?** We claim an **insight + design-choice extension** (explicitly avoiding "first/novel"): extending Smith-predictor dead-time conservatism and Gneiting quantile optimality to hidden un-timestamped ages and frozen learned policies, unifying the strong in-order heuristic at $\alpha = 1$. *Status*: **Supported**.

### 2. Clarity
- **Reproducibility from text?** Every equation (exact age, feasible bound, right-censored EM, discrete hazard, telescoping posterior, quantile rule, rollout clip, calibration formula), hyperparameters, seed splits, and scenario definitions are specified in §3 and Appendix C. *Status*: **Supported**.
- **Every module motivated & consistent terminology?** Yes: fast forgetting $\tau=12$ targets M3, single-age choice targets M1, upper quantile $\alpha$ targets M2, local calibration targets the HalfCheetah boundary. Exact terms match `docs/PAPER_STORY.md` §6 throughout. *Status*: **Supported**.
- **Headline numbers paired with comparators & readability budget?** Every headline metric cites its exact comparator and direction; see §1.2 for measured sentence lengths and appendix exceptions. *Status*: **Supported**.

### 3. Strength of Results
- **Meaningful gains, not marginal?** Over posterior averaging: up to +1,133.3 (Hopper held-out), +934.7 (4× real 5G/WiFi), +445.3 (Walker2d), +176.9 (HalfCheetah calibrated), +4.82 pp / +3.01 pp (StackCube held-out). Over in-order arrival: +323.3 / +323.6 on Hopper held-out priority shifts, +262.4 on high-reordering `5g_tmobile` 4×, +608.6 on HalfCheetah calibrated. *Status*: **Supported**.
- **Adverse & exploratory results visible in proportion?** Yes: (a) right-censoring ablation null effect in §4.1 & Table 1; (b) fixed $\alpha=0.90$ loses to Post-Avg on HalfCheetah (−341.6), stated in the abstract, §4.3 & Table 3; (c) unmet superiority criteria on Walker2d and StackCube, and the two traces with negative point estimates, stated in §4.3 & §5.4; (d) non-inferiority of $\hat{\alpha}$ vs 0.90 explicitly stated as *not established* on Hopper and StackCube in §4.4 & §5.4, with the nonlinear multi-step cliff rationale explicitly tagged as exploratory. *Status*: **Supported**.

### 4. Completeness
- **Key baselines, ablations, secondary metrics, runtime?** Includes Direct, Post-Avg (slow & fast forgetting), MAP, In-Order, UQ (fixed & calibrated), Oracle-Age; four-stage decomposition across all 12 Hopper scenarios (Table B1); secondary StackCube metrics (Table B3); per-trace wireless distribution audit (Table B4); PickCube ceiling check (Table C1); Tesla T4 runtime latency (Table C2). *Status*: **Supported**.

### 5. Soundness
- **Leakage prevention & follow-up disclosure?** Selection/calibration seeds (`101–102`) are strictly disjoint from held-out seeds (`103–105`). The follow-up nature of the cost-ratio calibration study is explicitly disclosed in §3.5 and §4.4, along with the $+10{,}000{,}000$ evaluation seed shift. *Status*: **Supported**.
- **Unreasonable assumptions or overclaims?** Simulation-only evaluation and deterministic 1-step lossless ACK assumptions are explicitly bounded in §5.4. Fixed-delay OOD error diagnostic avoids causal overclaims because the lone zero-delay fall also reached $\|z\|_2 = 6.95$. Four-task calibration distinguishes prespecified partial inequalities from the empirical total ordering `0.40 < 0.50 < 0.65 < 0.75`. *Status*: **Supported**.

---

## 4. Key Numerical Traceability Audit (Corrections Applied During Polishing)

1. **Four-stage decomposition on `ood_support_shift` (§4.2 & Table B1)**: Verified directly against `results/revision/E3/decomposition.csv` L42–45. Stage 4 (`MAP(12) -> UQ(12, 0.90)`) adds `+486.9` to `+830.5` on five stochastic scenarios and `+99.3` on `ood_support_shift` (where Stage 3 `Post-Avg(12) -> MAP(12)` already added `+379.0`). Fixed in both `paper/manuscript.tex` and `docs/PAPER_STORY.md`.
2. **Table 3 `UQ - Direct` on Walker2d & HalfCheetah**: Replaced un-bootstrapped 4-scenario mean with exact per-scenario paired ranges from `results/revision/E4/paired.csv` (`+1,372.6 to +5,295.5` on Walker2d; `+26.3 to +464.8` on HalfCheetah), with full per-scenario 95% CIs added in Appendix Table B2 (`tab:app_cross_loco`).
3. **Table 2 cross-reference to 12-scenario Hopper table**: Added complete 12-scenario Hopper held-out returns + four-stage decomposition in Appendix Table B1 (`tab:app_hopper_full`) directly from `results/revision/E3/{absolute,decomposition}.csv`.
4. **Measured trace zero-delay & OOO percentages (`tab:app_traces`)**: Verified directly from `results/revision/E5/trace_distribution.csv` (stored already as percentages, e.g., `99.6%`, `8.57%`).

---

## 5. Figures

Claude draws the figures. Codex supplies simulator renders. Data figures come straight from the result files, so a changed result needs only a rerun. Paths below are relative to `paper/figures/`.

| Fig | Label | File | Content | Sources |
|---|---|---|---|---|
| 1 | `fig:framework` | `fig1_framework.pdf` | One stale observation of unknown age, two ways to use the same age posterior: average over ages, or commit to one upper-quantile age. | `source_tables/posterior_example.csv` for the bars; renders in `assets/hopper_strip/` and `assets/qualitative/` for the robots |
| 2 | `fig:timing` | `fig2_timing.pdf` | Schematic for §3.1. (a) One packet overtakes two others; (b) what the server can tell at each step: an age range when the observation changes, the exact age when it does not | `source_tables/timing_example.csv`; the StackCube render in `assets/portraits/` |
| 3 | `fig:mechanisms` | `fig3_mechanisms.pdf` | (a) exact, older and younger age estimates; (b) return of the two rules and the paired gap; (c) return against a fixed age offset; (d) hit rate against τ | `source_tables/{age_hit_rate,age_offset_curve,forgetting_sweep}.csv`, `results/revision/T6/{absolute,paired}_hopper.csv` |
| 4 | `fig:ood_diag` | `fig4_ood_diag.pdf` | Open-loop error and state norm when the true age is known | `results/revision/E2/dm4prime/{open_loop_mse,step_metrics}.csv` |
| 5 | `fig:hopper_holdout` | `fig5_hopper_holdout.pdf` | (a) return under six stochastic regimes; (b) ablation that changes one part at a time | `results/revision/E3/absolute.csv`, `source_tables/ablation_pooled.csv` |
| 6 | `fig:episode` | `fig6_episode.pdf` | One replayed episode: (a) age used minus true age for each rule; (b) renders before the first fall and the step at which each run fell | `source_tables/qualitative_{hopper_ood_changepoint,replay_returns}.csv`, `assets/qualitative/` |
| 7 | `fig:transfer` | `fig7_transfer.pdf` | (a, b) five traces at native scale and 4×; (c–e) Walker2d, HalfCheetah and StackCube, each with a render of the task | `results/revision/E5/absolute.csv`, `results/revision/E4/absolute.csv`, `results/revision/StackCube_v2/main/absolute.csv`, `assets/portraits/` |
| 8 | `fig:calibration` | `fig8_calibration.pdf` | (a) split of the one-step error cost and α̂; (b, c) paired gain over posterior averaging at α = 0.90 and at α̂ | `results/revision/E6/{calibration/costs,holdout/pooled}.csv`, `results/revision/StackCube_v2/e6/{calibration/scene_costs,holdout/pooled}.csv` |

- **Rebuild.** Figs. 3–8: run `python make_data_figures.py` in `src/` (needs matplotlib and Arial). It writes the PDFs and 300 dpi PNGs in `preview/`. Figs. 1 and 2: run `src/fig1/build_fig1.py` and `src/fig2/build_fig2.py`, which need FigGenie and also write the editable `.pptx` files in the same folders. Renders: see `src/assets/README.md`.
- **Episode in Figs. 1 and 6.** The rule was fixed before any pose was rendered: rank the 60 re-simulated pairs by the return gain of UQ over Post-Avg and take the lower median (seed 104, episode 16). All three rules fall, and In-Order lasts 15 steps longer than UQ. Do not swap it for a more favourable episode. The text reports both facts and gives win counts from the published evaluation.
- **Tables in `source_tables/`.** `src/prepare_figure_data.py` derives them, except the two `qualitative_*` tables, which the scripts in `src/assets/` write. The age tables replay the delay channel without a policy, and so does `timing_example.csv`, with seven made-up delays. The pooled intervals of `ablation_pooled.csv` and `age_offset_curve.csv` need the archived per-episode run summaries, which are not in the repository. `tests/test_paper_figure_data.py` checks the tables against the published results.
- **Conventions.** Figures are drawn at final size (160 mm across both columns, 76 mm in one) in Arial at 7.5–8 pt (Figs. 1 and 2 in the metric-compatible Arimo at 8–8.5 pt). Each method keeps one colour throughout. Bar axes start at zero. Error bars are 95% hierarchical bootstrap intervals. Every figure was also checked in grayscale.

---

## 6. Author & Pre-Submission Action Items (Before Uploading to AJSE)

The 2026-12-27 proof carries over the six authors, their order, five affiliations, CRediT roles and four grant numbers from the previous submission. Zhantu Liang and Tao Gong are the two corresponding authors. Jiancheng Ji remains fifth author. The [coauthors’ published funding statement](https://zhjc.cbpt.cnki.net/portal/journal/portal/client/paper/bdd5731c76eeb13da3a4eeffae92ac57) identifies grant 2026ZD1609500 as a National Science and Technology Major Project. Code availability links to the [current implementation](https://github.com/Casey-sketch-cyber/CADR).

A local pdfLaTeX build with BibTeX and two further pdfLaTeX passes produced 28 pages. Page 1 contains both correspondence addresses and page 18 contains the declarations. All 37 references resolve. There are no blank pages, missing glyphs or overfull boxes.

1. Confirm that the carried-over CRediT roles and funding apply to the revision. Add ORCIDs if available. Decide how readers may obtain the two original WiFi traces. Only aggregate results and manifests are in the repository for these traces.
2. Resolve the scope and preprint questions above. Confirm the four suggested reviewers and the submission system’s file layout.
3. Supply the original figure files separately (`paper/figures/*.pdf`).
4. After any final edits, rebuild with pdfLaTeX, BibTeX and two further pdfLaTeX passes. Check the title page, float placement, hyperlinks, declarations and bibliography in the submission proof.
