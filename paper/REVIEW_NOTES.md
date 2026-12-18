# Review Notes & Verification Dossier (AJSE LaTeX Manuscript)

> **Purpose**: Companion working notes kept outside `paper/manuscript.tex` per `paperwrite` (`SKILL.md` §9 & §11) for Claude's formal review and figure production. Do **not** submit this file to the journal.

- **Target journal**: *Arabian Journal for Science and Engineering* (AJSE, Springer, Journal ID `13369`, SCIE hybrid/subscription track)
- **Official template installed**: Springer Nature LaTeX Authoring Template v12 (`paper/sn-jnl.cls`, Version 3.1 Dec 2024; `paper/sn-mathphys-num.bst`)
- **Authoritative manuscript**: `paper/manuscript.tex` (single self-contained `.tex` file, no `\input`, `\documentclass[pdflatex,iicol,sn-mathphys-num]{sn-jnl}`)
- **Bibliography**: `paper/references.bib` (37 entries checked with limitations below, all 37 cited in `paper/manuscript.tex`)

---

## 1. Proof and evidence checks (2026-12-17)

### 1.1 AJSE and rendered proof

The [AJSE guide](https://link.springer.com/journal/13369/submission-guidelines) recommends two columns. The abstract has 247 words and the paper has five keywords. See `docs/PAPER_STORY.md` §0 for the full checklist and unresolved requirements. The committed class and style blobs match the [official v12 ZIP](https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12) byte for byte. The class retains CR-only endings. A Windows checkout can expand LF in the BST.

| Test | Result |
|---|---|
| Tectonic 0.15.0 (XeTeX, integrated BibTeX), isolated build | 25 pages, 0 errors, 0 undefined citations or references, 0 overfull horizontal or vertical boxes, 0 PDF `??` markers |
| Structure | 57 distinct labels, 37 bibliography entries rendered. Numeric sequences match row by row across all 12 tables against a408a44. |
| Visual inspection of all pages | Proposition 1 on p. 5, Algorithm 1 on p. 7, six figure placeholders, Tables 1–4 on pp. 10, 12–14 including the rightmost contrast in Table 3. References on pp. 23–25. |
| Appendix destinations checked in PDF | A1–A2 on pp. 16–17, B1–B4 on pp. 18–21, C1–C2 on p. 22. B1, B2 and B4 rotate. |
| Remaining diagnostics | Underfull boxes, font substitutions, bookmark and empty-anchor warnings, and repeated PDF object messages. All 12 table destinations resolve to the correct pages. No local pdfLaTeX run. |

### 1.2 Readability

Adapted the paperwrite §8 sentence count to a clean prose export. Removed floats, headings, citations, reference numbers, display equations, declarations and TeX commands. Counted whitespace tokens, retained simple inline numbers and represented other inline math by one token. Labels count named abbreviations such as UQ, MAP, OOD and Post-Avg. The results are diagnostic and depend on sentence splitting.

| Section | Words | Sentences | Mean | Max | >35 | Numbers/100 | Labels/100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Abstract | 247 | 10 | 24.7 | 34 | 0.0% | 1.6 | 0.0 |
| 1 | 593 | 32 | 18.5 | 31 | 0.0% | 0.7 | 0.0 |
| 2 | 409 | 20 | 20.4 | 35 | 0.0% | 0.0 | 0.0 |
| 3 | 1833 | 95 | 19.3 | 41 | 3.2% | 1.4 | 0.5 |
| 4 | 1839 | 100 | 18.4 | 34 | 0.0% | 6.3 | 0.1 |
| 5 | 508 | 29 | 17.5 | 31 | 0.0% | 0.0 | 0.0 |
| 6 | 148 | 8 | 18.5 | 36 | 12.5% | 0.7 | 0.0 |
| A | 123 | 4 | 30.8 | 52 | 25.0% | 6.5 | 0.8 |
| B | 45 | 1 | 45.0 | 45 | 100.0% | 0.0 | 0.0 |
| C | 287 | 12 | 23.9 | 66 | 25.0% | 14.6 | 1.4 |

Across 6,032 words and 311 sentences, mean length is 19.4 words and 9 sentences (2.9%) exceed 35 words. Each main section meets the mean and long-sentence limits. Appendices A and B exceed the mean target. A, B and C exceed the long-sentence share, with just one sentence in B. Author review is appropriate before any prose changes.

### 1.3 Bibliographic evidence

Checked 22 original DOI records against Crossref and 15 arXiv records (two overlaps). Used published versions for differences in author order, names or title, including [Bouteiller](https://dblp.org/rec/conf/iclr/BouteillerRBPB21.html), RSS 2023/2025 and [Zhan](https://proceedings.iclr.cc/paper_files/paper/2026/hash/da1131a86ac3c70e0b7cae89c3d4df22-Abstract-Conference.html). Checked [Karamzade 2024](https://dblp.org/rec/conf/rlc/Karamzade0KF24.html), [L4DC 2026](https://proceedings.mlr.press/v331/karamzade26a.html) and [IQL](https://openreview.net/forum?id=68n2s9ZJWF8). Added volumes and pages for [Wu](https://proceedings.mlr.press/v267/wu25ag.html), [Wikman](https://proceedings.mlr.press/v306/wikman26a.html) and [Black](https://proceedings.neurips.cc/paper_files/paper/2025/hash/300ccb2187dedd4edcc07f7e76d8e553-Abstract-Conference.html), including the NeurIPS DOI. PAM now prints Springer, Cham. Five miscellaneous entries now show arXiv links.

[Holm](https://www.jstor.org/stable/i412579) was checked against the issue contents. [Smith 1957](https://scispace.com/papers/closer-control-of-loops-with-dead-time-15zeldgtua) has secondary support only. No DOI was established for either. No pagination or DOI was inferred for records without those fields. Confirm acceptance or obtain editorial guidance for Georges, Lee, Mednikov, Wafi and Younis, currently cited as preprints.

### 1.4 Numerical checks against a408a44

- Re-ran `scripts/revision/age_posterior_check.py` with seed 0. Each distribution uses 200,000 steps including initialization. All five A1 pairs match. Lines 194 and 303 describe the selected long-delay rows. Other printed bounds include legacy TV 0 and 0.206, so the range does not cover every bound.
- The three local 5G CSV hashes match `E5/plan/manifest.json`. The AT&T inferred outage starts 1,000 ms after the preceding sample. The design note `gemini_e4e5_design.md` line 219 and converter lines 164, 250–251 specify (1,000, 5,000] ms. The manifest confirms half RTT, 50 ms and scales 1 and 4. No original converter invocation was retained in E5. Failed WiFi pings also map to the maximum delay (`src/dt_corl_delay/wifi_traces.py` line 83), and the manuscript now says so.
- Checked T6 paired returns and PickCube, P2a hit rates, E1 offsets, E3 absolute, paired and decomposition rows, E4 pooled, paired and timing rows, E5 scaled contrasts, E6 calibration and held-out results and StackCube v2 main and calibration results. The six E3 oracle-gap fractions span 34.10%–69.57%. The calibrated HalfCheetah gain rounds to 621.7 and the StackCube oracle difference to 0.44 pp.
- **Walker2d timing scope (resolved).** The runtime sentence now names the four priority Walker2d scenarios. Over those, `E4/timing.csv` gives UQ 3.40–15.78 ms and Post-Avg 3.45–16.27 ms. Including IID in-support would lower the minima to 3.09 and 3.17 ms. Table C2 shows three of the four priority scenarios.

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
  - §3.1 因果接口（Eq. 1–3）：无变化知精确年龄，有变化得可行上界 $K_t$；自然导出无时延确知为 0 与按顺序到达基线。
  - §3.2 快遗忘右删失估计与精确离散风险率后验（Eq. 4–6, Prop. 1）：证明存活因子相消为可行支撑截断，同时揭示慢遗忘在突变后制造低估偏置的数学机理。
  - §3.3 单年龄非对称上分位数决策（Eq. 7–9, Alg. 1）：由 Gneiting 损失导出 $\alpha^* = c_{\text{under}}/(c_{\text{under}}+c_{\text{over}})$；明确无时延旁路、5 成员增量动力学展开、IQL 成员动作平均与 DP 成员状态平均 + 8 步分块队列。
  - §3.4 局部代价比校准协议（Eq. 10–11）：独立校准种子、固定内点时延 $s \in \{2, 4\}$、首包后 $\pm 1$ 扰动（0% 截断）、零自由度映射至 0.05 格点。
  - §3.5 平台、基线与统计口径：4 任务、5 条实测轨迹、6 方法统一命名、Tesla T4 配对评测、10,000 次层次 bootstrap、选参/留出种子严格隔离、如实披露后续校准研究及 $+10^7$ 平移评测种子。
- **Section 4（实验与结果，4 结论式小节，每节由上一节答案自然引出问题）**
  - §4.1 精确后验为何在闭环失效（Fig. 2–3, Table 1）：先呈现剪刀差与右删失无独立增益 → 逐项隔离 M1 动作平均、M2 $\pm 1/\pm 2$ 代价不对称、M3 遗忘惯性 → 末尾用部署态 OOD 误差放大 13–21× 解释与真实年龄上界的剩余差距（不做单向因果断言）。
  - §4.2 留出运动策略上验证全组件（Fig. 4, Table 2, Table B1）：选参种子锁定 $(\tau=12,\alpha=0.90)$ → 留出种子四阶拆解证明每个模块不可或缺 → 留出主结果全面通过预注册检验（补回 34%–70% oracle 差距）。
  - §4.3 实测 5G/WiFi 与跨任务零调参迁移及边界（Fig. 5, Table 3, Tables B2–B4, C1–C2）：实测无线轨迹全部通过（解释原生持平源于 82.6%–99.6% 零时延）→ Walker2d 与 DP StackCube 安全持平偏正 → HalfCheetah 暴露无终止动力学边界（相对平均法 −341.6）→ 简报毫秒级 T4 耗时与 PickCube 天花板核验。
  - §4.4 局部代价比校准与留出扭转（Fig. 6, Table 4）：明确交代后续研究防泄漏设计 → 4 任务全部通过方向性检验并呈现 $0.40 < 0.50 < 0.65 < 0.75$ → HalfCheetah 留出扭转 +621.7 且反超平均法 +176.9 → 如实报告其余三任务相对 0.90 点估计偏负、未确立非劣性，并给出探索性非线性悬崖解释。
- **Section 5（讨论与局限，4 小节）**
  - §5.1 核心认知收束 → §5.2 相对经典控制与延迟 RL 定位 → §5.3 两步工程部署指引 → §5.4 四条简洁边界（局部线性校准局限、相对按顺序到达空间、仿真与无损 1 步 ACK 假设、OOD 状态动力学误差）。
- **Section 6（结论，1 精炼段）** + **Declarations（8 项完整）** + **Appendices A–C（8 张附录表）**。

---

## 3. Adversarial Self-Review (`SKILL.md` §9)

### 1. Contribution
- **What new knowledge do readers gain?** Hidden-age delay compensation for frozen nonlinear policies is governed by asymmetric decision loss rather than posterior calibration alone; eliminating cross-age action averaging and biasing single-age selection to a cost-aligned upper quantile resolves the inference–control paradox. *Status*: **Supported** (`results/revision/T6`, `E1`, `E3`, `E6`).
- **Is the failure meaningful and non-trivial?** Yes: replacing legacy CDF truncation with an exact discrete-hazard posterior cuts TV error to $\le 0.003$ and beats in-order arrival on exact-age accuracy by +12 to +24 pp, yet still loses up to 985.5 return points under posterior averaging. *Status*: **Supported**.
- **Is the idea non-obvious, and what novelty type is claimed?** We claim an **insight + design-choice extension** (explicitly avoiding "first/novel"): extending Smith-predictor dead-time conservatism and Gneiting quantile optimality to hidden un-timestamped ages and frozen learned policies, unifying the strong in-order heuristic at $\alpha = 1$. *Status*: **Supported**.

### 2. Clarity
- **Reproducibility from text?** Every equation (exact age, feasible bound, right-censored EM, discrete hazard, telescoping posterior, quantile rule, rollout clip, calibration formula), hyperparameters, seed splits, and scenario definitions are specified in §3 and Appendix C. *Status*: **Supported**.
- **Every module motivated & consistent terminology?** Yes: fast forgetting $\tau=12$ targets M3, single-age choice targets M1, upper quantile $\alpha$ targets M2, local calibration targets the HalfCheetah boundary. Exact terms match `docs/PAPER_STORY.md` §6 throughout. *Status*: **Supported**.
- **Headline numbers paired with comparators & readability budget?** Every headline metric cites its exact comparator and direction; see §1.2 for measured sentence lengths and appendix exceptions. *Status*: **Supported**.

### 3. Strength of Results
- **Meaningful gains, not marginal?** Over posterior averaging: up to +1,133.3 (Hopper held-out), +934.7 (4× real 5G/WiFi), +445.3 (Walker2d), +176.9 (HalfCheetah calibrated), +4.82 pp / +3.01 pp (StackCube held-out). Over in-order arrival: +323.3 / +323.6 on Hopper held-out priority shifts, +262.4 on high-reordering `5g_tmobile` 4×, +608.6 on HalfCheetah calibrated. *Status*: **Supported**.
- **Adverse & exploratory results visible in proportion?** Yes: (a) right-censoring ablation null effect in §4.1 & Table 1; (b) fixed $\alpha=0.90$ failure on HalfCheetah (−341.6 vs Post-Avg) highlighted as a structural boundary in §4.3 & Table 3; (c) safe-parity outcome on Walker2d, StackCube, and native wireless traces stated plainly in §4.3 & §5.4; (d) non-inferiority of $\hat{\alpha}$ vs 0.90 explicitly stated as *not established* on Hopper and StackCube in §4.4 & §5.4, with the nonlinear multi-step cliff rationale explicitly tagged as exploratory. *Status*: **Supported**.

### 4. Completeness
- **Key baselines, ablations, secondary metrics, runtime?** Includes Direct, Post-Avg (legacy & fast), MAP, In-Order, UQ (fixed & calibrated), Oracle-Age; four-stage decomposition across all 12 Hopper scenarios (Table B1); secondary StackCube metrics (Table B3); per-trace wireless distribution audit (Table B4); PickCube ceiling check (Table C1); Tesla T4 runtime latency (Table C2). *Status*: **Supported**.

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

## 5. Figure Handoff Spec for Claude (`paper/figures/`)

All six figures are sequentially ordered 1–6 matching both `paper/manuscript.tex` and `docs/PAPER_STORY.md` §5. Replace the `\fbox` placeholder in `paper/manuscript.tex` by uncommenting the matching `\includegraphics` line once rendered:

| Fig | `\label` | Expected File | Exact Source Files | Visual Spec |
|---|---|---|---|---|
| **Fig. 1** | `fig:framework` | `figures/fig1_framework.pdf` | Conceptual (`src/dt_corl_delay/{delay_belief,upper_quantile,controllers,maniskill_diffusion}.py`) | Top-tier vector diagram, minimal noun labels, **no explanatory sentences or numbers**: muted posterior-averaging path vs. highlighted fast-decaying hazard posterior → single-age $\alpha$-quantile (showing $\alpha=1$ = In-Order and $\hat{\alpha}$ guide) → dynamics rollout → frozen IQL / DP |
| **Fig. 2** | `fig:mechanisms` | `figures/fig2_mechanisms.pdf` | `docs/revision/notes/P2a_decision.md`, `results/revision/T6/paired_hopper.csv`, `results/revision/E1/offset_summary/{absolute,paired}.csv`, `results/revision/E2/discussion/estimator_quantile_sweep_seed101_8ep.txt` | 3-panel Hopper mechanism figure: (a) accuracy vs. closed-loop return scissor gap; (b) $\delta \in \{-2,-1,0,+1,+2\}$ asymmetric cost bowl; (c) post-changepoint 60-step accuracy & bias across $\tau \in \{8,12,24,48\}$ |
| **Fig. 3** | `fig:ood_diag` | `figures/fig3_ood_diag.pdf` | `results/revision/E2/dm4prime/{open_loop_mse,step_metrics}.csv`, `results/revision/E1/dynamics/dynamics_horizon_mse.csv` | Compact 2-panel deployment-state diagnostic: 16-step open-loop MSE & $\|z\|_2$ p95 across offline, clean online, full delayed, and pre-fall 32-step windows (`fixed_delay_8/16`) |
| **Fig. 4** | `fig:hopper_holdout` | `figures/fig4_hopper_holdout.pdf` | `results/revision/E3/{decomposition,absolute,paired}.csv` | 2-panel Hopper held-out (`103–105`): (a) 4-stage decomposition paired gains; (b) 6 stochastic regimes absolute return (`Direct`, `Post-Avg(48)`, `In-Order`, `UQ(12,0.90)`, `Oracle-Age`) |
| **Fig. 5** | `fig:transfer` | `figures/fig5_transfer.pdf` | `results/revision/E5/{paired_by_scale,paired_by_trace}.csv`, `results/revision/E4/{pooled.csv,decision.json}`, `results/revision/StackCube_v2/main/{absolute,pooled}.csv` | 2-panel transfer figure: (a) 5 measured 5G/WiFi traces (native & $4\times$) paired forest plot with $-100$ safety band; (b) clean-normalized gain ordering + HalfCheetah vs Post-Avg negative contrast + StackCube priority occupancy |
| **Fig. 6** | `fig:calibration` | `figures/fig6_calibration.pdf` | `results/revision/E6/calibration/costs.csv`, `results/revision/E6/holdout/pooled.csv`, `results/revision/StackCube_v2/e6/calibration/scene_costs.csv`, `results/revision/StackCube_v2/e6/holdout/pooled.csv` | 2-panel calibration climax: (a) 4-task relative local costs & $\hat{\alpha}$ step (`0.40 < 0.50 < 0.65 < 0.75`); (b) held-out shifted-seed forest plots (MuJoCo return & StackCube pp) highlighting HalfCheetah $+621.7$ reversal & all-4-task gains vs legacy Post-Avg |

---

## 6. Author & Pre-Submission Action Items (Before Uploading to AJSE)

1. Fill in names, affiliations, corresponding email and any ORCIDs. Complete funding, WiFi access, repository URL and author contributions.
2. Resolve the scope and preprint questions above. Confirm the four suggested reviewers and the submission system’s file layout.
3. Replace all six placeholders with the final vector artwork and supply the original graphics separately.
4. Rebuild with pdfLaTeX, BibTeX and two further pdfLaTeX passes after inserting artwork. Recheck float placement, hyperlinks, declarations and bibliography before submission.
