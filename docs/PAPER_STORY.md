# Paper Story and Outline: Cost-Asymmetric Quantile Age Decisions for Frozen Policies under Hidden Observation Delays

> 遵循写作规范：`paperwrite/skills/research-paper-story-writing/SKILL.md`、`paperwrite/templates/PAPER_STORY_TEMPLATE.md` 及 `docs/revision/GEMINI_PAPER_BRIEF.md`。
>
> **证据铁律**：本文与未来正文中的每一个数字均来自 §8 所列的已提交仓库结果文件，不引入未核实数值；所有文献仅引用 `paper/references.bib` 中经 Crossref / arXiv / DBLP 核实的条目，未核实条目一律写 `[CITE: …]`。
>
> **内部标签禁令**：正文中绝不出现 `E1–E6`、`P2a`、`P2b-1`、`T6`、`T10`、`D-M4′`、PR 编号或数据遗失经过；仅在本文 §8 证据索引与内部备注中用于定位仓库文件。

---

## 0. Target Venue Specification (*Arabian Journal for Science and Engineering*, Springer)

经核对 Springer *Arabian Journal for Science and Engineering*（AJSE，Journal ID `13369`，ISSN `2193-567X` / `2191-4281`，中科院 3 区，SCIE 混合非强制 OA）官方投稿指南与 Springer Nature 官方 LaTeX 模板（v12 / `sn-jnl.cls` Version 3.1 Dec 2024），本文采用以下投稿规格：

| 规格项 | *Arabian Journal for Science and Engineering* 要求 | 本文执行口径 |
|---|---|---|
| **LaTeX 模板** | Springer Nature 官方模板 `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`，单文件 `.tex` 提交（不使用 `\input` 拆分），配套 `sn-jnl.cls`、`sn-mathphys-num.bst` 与 `.bib` | 直接在 `paper/manuscript.tex` 中撰写完整可编译 LaTeX，主文保持干净（中文提纲、角色标注与对抗自审放在独立审阅文档 `paper/REVIEW_NOTES.md`） |
| **结构** | 标准工程与计算机科学期刊结构：Abstract → Keywords → Introduction → Related Work → Problem Formulation and Method → Experiments and Results → Discussion and Limitations → Conclusion → Declarations → Appendices → References | 按 SKILL 第 1 节顺序规划并定稿，Results 小节采用结论式小标题 |
| **摘要（Abstract）** | **150–250 词**，单段自洽，不含未定义缩写、公式编号与参考文献 | 控制在 **200–230 词**，遵循 SKILL §4 通俗摘要规范，至多 ~6 个关键数字，不用内部符号 |
| **关键词（Keywords）** | **4–6 个**，通过 `\keywords{...}` 声明 | 5 个精准关键词（见 §3） |
| **Highlights** | AJSE 不强制要求 Highlights | 不单列 Highlights，聚焦摘要与图文清晰度 |
| **正文篇幅与可读性** | 无硬性页数上限，强调工程严谨性与可读性 | 遵循 SKILL §8 可读性预算：平均句长 $\le 25$ 词（目标 20–23），$>35$ 词句子 $<5\%$（上限 $\le 15\%$），Results/Discussion 术语标签 $\le 2$/百词，Results 数字 $\le 8\text{–}12$/百词 |
| **参考文献格式** | Springer Math & Physical Sciences 数字方括号顺序引用（`sn-mathphys-num.bst`，`[1]`、`[2, 3]`） | 全部来自核实后的 `paper/references.bib`（37 条，兼容 `doi`、`eprint`、`archivePrefix`） |
| **强制声明（Declarations）** | 参考文献前无编号 `\section*{Declarations}` 列出：*Funding*、*Conflict of interest / Competing interests*、*Ethics approval and consent to participate*、*Consent for publication*、*Data availability*、*Materials availability*、*Code availability*、*Author contribution*（不适用项写 `Not applicable`） | 在 `paper/manuscript.tex` 末尾按 `sn-jnl` 模板完整列出全部 8 项声明 |

---

## 1. The Story in Five Sentences

1. **Context and stakes（背景与现实痛点）**：
   Offloading large learned policies—such as offline reinforcement learning and diffusion policies—to remote servers or cloud robotics middleware places variable, un-timestamped communication delays inside the real-time control loop, where retraining the policy for every network regime is prohibitively expensive (`\cite{falanga2019latency,ichnowski2023fogros2,chen2025fogros2plr}`).
   *(中文核心：把大型学习策略部署到云端或远程服务器时，变化且无时间戳的网络时延进入实时控制回路，而按网络条件重训策略代价过高。)*
2. **Gap, and why current approaches cannot close it（缺口与现有方法为何失效）**：
   Existing delay-aware learning methods either retrain policies assuming known delays (`\cite{bouteiller2021random,wu2025dfbt,zhan2026dtcorl}`) or, when keeping the policy frozen, average actions across candidate observation ages weighted by a Bayesian delay posterior—yet we show that a more accurate Bayesian age posterior can still degrade closed-loop control because action averaging distorts multimodal responses, underestimating age is far costlier than overestimating it in failure-prone dynamics, and slow delay estimators lag behind regime shifts.
   *(中文核心：现有方法要么需要重训或假设时延已知，要么对冻结策略做多候选年龄的后验动作平均；但我们发现，年龄后验更准反而可能导致闭环控制更差，根源在于动作平均失真、误差代价不对称与估计器惯性。)*
3. **Our approach and its key idea（我们的核心突破与方法）**：
   We replace posterior averaging with a single-age **upper-quantile age decision rule** coupled with a fast-decaying discrete-hazard posterior: rather than blending actions across ages, the controller rolls forward from one conservative age chosen at the $\alpha$-quantile of the feasible posterior—generalizing the classical Smith-predictor "err on the older side" heuristic (`\cite{hocken1983mismatch,georges2006upper}`) via asymmetric decision theory (`\cite{gneiting2011quantiles}`), unifying the in-order arrival fallback at $\alpha = 1$, and setting $\alpha$ from the task's local under- versus over-estimation cost ratio.
   *(中文核心：用“快遗忘离散风险率后验 + 单年龄上分位数决策”替代后验动作平均，将经典 Smith 预估器“宁旧勿新”的经验推广到隐藏年龄与冻结学习型策略，以 $\alpha=1$ 统一按顺序到达基线，并用局部代价比确定 $\alpha$。)*
4. **Main findings（核心定量发现，2–3 组关键数字）**：
   On held-out locomotion policies under non-stationary delays, single-age upper-quantile control ($\tau = 12, \alpha = 0.90$) outperforms posterior averaging by up to **+1,133 return** on Markov switching and **+837** on out-of-distribution changepoints (and beats the strong in-order fallback by **+323** and **+324** on drifting and changepoint stress tests), achieves **+935 return** over posterior averaging on scaled real 5G/WiFi traces, and—when local cost-ratio calibration satisfies both prespecified directional predictions across IQL and Diffusion Policy ($\hat{\alpha}_{\text{HalfCheetah}} = 0.40 < \min(0.65, 0.75)$ and $0.40 < \hat{\alpha}_{\text{StackCube}} = 0.50 \le 0.75$, empirically ordering as **0.40 < 0.50 < 0.65 < 0.75**)—reverses the fixed-quantile failure on a non-terminating runner by **+622 return** over fixed $\alpha = 0.90$ and **+177** over posterior averaging.
   *(中文核心：在留出策略上单年龄上分位数大幅超越后验平均并超越按顺序到达基线，在实测 5G/WiFi trace 加速档上领先平均法 +935；局部代价比在横跨 IQL 与扩散策略的 4 个任务上全部满足预注册方向性预测并呈 0.40 < 0.50 < 0.65 < 0.75 实证排序，并在无终止任务 HalfCheetah 上把落后平均法扭转为显著胜出。)*
5. **Implication / new understanding（新认知与实践启示）**：
   Under hidden observation delays, **accurate age inference does not imply good closed-loop control**: inference-time delay compensation for frozen policies is governed by asymmetric decision loss rather than posterior calibration alone, so selecting a single cost-aligned quantile age is a simple, lightweight drop-in alternative to posterior averaging.
   *(中文核心：隐藏观测年龄下，推断更准不等于控制更好；冻结策略的推理期补偿应遵循非对称决策损失而非对称后验平均，单年龄分位数决策是轻量且原则性的即插即用替代方案。)*

**New understanding (one-sentence core message / 一句话核心认知)：**
> **For frozen learned policies under hidden observation delays, averaging actions over an accurate age posterior is harmful; selecting a single age at a cost-asymmetric upper posterior quantile resolves the inference–control mismatch and links conservatism directly to the task's under- versus over-estimation cost ratio.**

---

## 2. Key Content Map

| Key content | This paper | Feeds |
|---|---|---|
| **Task / question** | Inference-time compensation for **frozen** pretrained policies (offline RL and action-chunking Diffusion Policy) deployed over networks with **hidden, non-stationary observation delays** and delayed packet acknowledgements (no observation timestamps, no policy retraining). | Intro P1 |
| **Target quantity** | Closed-loop task performance under synthetic non-stationary delays and measured 5G/WiFi traces: cumulative episodic return (MuJoCo locomotion) and mean success occupancy in percentage points (ManiSkill StackCube manipulation), with zero degradation at zero delay and millisecond-level runtime overhead. | Intro P1 |
| **Surface failure of current approaches** | (1) Delay-aware RL methods require retraining or known exact delays; (2) plug-in Bayesian posterior-averaging wrappers achieve higher age-estimation accuracy than the zero-statistics in-order heuristic (e.g., 75% vs. 63% on Markov switching; 72% vs. 48% on OOD changepoints), yet score **substantially worse** in closed-loop control (−985 and −413 return on Hopper). | Intro P2 |
| **Root cause** | Three coupled mechanisms sever age accuracy from closed-loop return: **(M1) multi-age action averaging** mixes incompatible policy actions across candidate ages; **(M2) asymmetric age-error cost** makes underestimating age (acting on stale observations as if fresh) far more damaging than overestimating it in failure-prone tasks (whereas over-prediction costs more in non-terminating tasks); **(M3) slow delay-estimator inertia** ($\tau = 48$) induces persistent under-estimation bias immediately after delay regime shifts. | Intro P2–P3 |
| **Our solution** | A unified single-age inference wrapper combining (i) a **fast-decaying censored-ACK delay estimator** ($\tau = 12$) with an exact **discrete-hazard age posterior** conditioned on observation changes, (ii) a **single-age upper-quantile decision rule** $k_t = \inf\{k : F_t(k) \ge \alpha\}$ that collapses to the in-order fallback at $\alpha = 1$ and guarantees zero-delay exactness by construction, and (iii) a **local $\pm 1$-step cost-ratio calibration rule** $\hat{\alpha} = c_{\text{under}}/(c_{\text{under}} + c_{\text{over}})$ to diagnose when conservatism should be relaxed. | Intro P4 |
| **Why it works** | Picking one plausible age removes action-averaging distortion (M1); fast exponential decay removes regime-switch lag (M3); and the upper $\alpha$-quantile is the Bayes-optimal point decision under piecewise-linear asymmetric age-error loss (`\cite{gneiting2011quantiles}`), neutralizing the steep underestimation cliff on fall-prone tasks (M2) while lowering $\alpha$ when over-prediction dominates. | Intro P4 |
| **Extra contributions** | (1) Exact discrete-hazard posterior formulation whose survival factors telescope to $p_t(k) \propto q_t(k)\mathbf{1}[k \le K_t]$, exposing why estimator lag maps directly into underestimation bias; (2) four-stage controlled mechanism decomposition isolating forgetting speed, single-age selection, and quantile level; (3) deployment-state error diagnostics explaining the residual oracle gap via out-of-distribution pre-failure states; (4) cross-architecture validation spanning IQL and action-chunked Diffusion Policy plus real 5G/WiFi latency trace replay. | Intro P5 |
| **New understanding (新认知)** | Better Bayesian age inference does not translate into better control of frozen policies unless the decision rule respects action non-convexity and asymmetric delay-mismatch costs; classical Smith-predictor mismatch intuition extends to hidden-age learned policies as a single-parameter quantile family indexed by cost asymmetry. | Abstract, Intro, Discussion |
| **Evidence** | Full claim-by-file trace in §8 (all numbers verified from committed files in `results/revision/`). | Results R1–R4 |

### Introduction Backward → Forward Check (per SKILL §3)

- **Backward reasoning（先逆推）**：
  1. *What problem do we solve, and why is there no well-established solution?* Remote/cloud execution of frozen large policies injects hidden, non-stationary network delays; retraining is impractical, and existing inference-time Bayesian wrappers assume accurate age posteriors + action averaging yield good control—which empirically fails.
  2. *What are our contributions?* (a) Mechanistic diagnosis of why accurate Bayesian age inference degrades closed-loop control (3 coupled mechanisms); (b) a unified fast-decaying hazard-posterior + single-age upper-quantile decision rule with cost-ratio calibration; (c) preregistered held-out validation across 4 tasks, 2 policy families (IQL and Diffusion Policy), and 5 measured 5G/WiFi traces.
  3. *Why do they solve the challenge, and what new understanding do they bring?* Single-age selection kills action-averaging distortion, fast forgetting kills transition lag, and cost-aligned quantiles match asymmetric mismatch loss—yielding the new principle that hidden-age control is a cost-asymmetric point-decision problem, not a posterior-averaging problem.
  4. *How does prior work lead naturally here?* Cloud robotics latency → delayed RL (retraining / known delay) → inference-time wrappers & NCS timestamp-free filtering (mean/averaging under linear-quadratic symmetry) → classical Smith-predictor mismatch asymmetry (`\cite{hocken1983mismatch}`) → our hidden-age, frozen-policy quantile formulation.
- **Forward narrative（再顺写）**：P1 云端/远程策略卸载与隐性非平稳网络时延 → P2 现有重训/已知时延方法与后验平均法为何失败（引出反直觉悖论与三重机理）→ P3 历史渊源（Smith 预估器失配不对称 + 非对称分位数决策论）→ P4 我们的方法（快遗忘风险率后验 + 单年龄上分位数 + 局部代价比校准，配 Figure 1）→ P5 实验总结与 3 条可验证贡献列表。

---

## 3. Title, Abstract, Keywords & Highlights

### Title Options（备选题目，遵循信息充分、无“首次/新颖”绝对词、避免“删失”卖点）

1. **Option 1（已选定工作标题，契合 *Arabian Journal for Science and Engineering* 工程与智能控制定位）**：
   *Cost-Asymmetric Quantile Age Decisions for Frozen Policies under Hidden Non-Stationary Observation Delays*
2. **Option 2（突出反直觉发现 + 解决方案）**：
   *When Accurate Delay Inference Hurts Control: Single-Age Quantile Compensation for Frozen Policies under Hidden Delays*
3. **Option 3（偏控制与工程框架风格）**：
   *Single-Age Upper-Quantile State Reconstruction for Frozen Policies under Hidden Variable Observation Delays*

*(定稿前请作者与 Claude 在 Option 1 与 Option 2 之间拍板；Option 1 兼顾方法名、核心机制“cost-asymmetric quantile age decisions”与任务边界“frozen policies under hidden non-stationary observation delays”。)*

### Keywords（5 个，满足 AJSE 4–6 个要求）

`Delayed observation control`, `Frozen offline policies`, `Asymmetric decision loss`, `Quantile age estimation`, `Networked robotics`

### Abstract Skeleton（目标 200–230 词，严格单段，遵循 SKILL §4 通俗摘要规范：无缩写堆砌、无内部代号、至多 ~6 个数字）

1. **Context（1 句）**：Running large pretrained control policies on remote servers introduces variable, un-timestamped observation delays into the feedback loop, where retraining the policy for each network regime is costly.
2. **Gap（1–2 句）**：Inference-time wrappers can roll a learned dynamics model forward to compensate for stale observations without modifying policy weights, yet we find that averaging actions across a more accurate Bayesian age posterior still degrades closed-loop control relative to a simple in-order arrival heuristic.
3. **Insight & Method（2 句）**：Diagnosing this paradox reveals three coupled causes: averaging actions across incompatible age hypotheses, strongly asymmetric costs between underestimating and overestimating observation age, and slow estimator adaptation across delay shifts. Here we introduce a single-age upper-quantile decision rule over a fast-decaying hazard age posterior, which selects one conservative age governed by the task's under- versus over-estimation cost ratio and recovers the in-order heuristic as its extreme boundary.
4. **Key Findings（2 句，≤6 个关键数字）**：On held-out locomotion policies under non-stationary delays, single-age upper-quantile control improves return by up to 1,133 points over posterior averaging and 324 points over in-order fallback, while outperforming posterior averaging by 935 points on scaled real 5G and WiFi latency traces. Across four benchmarks spanning offline reinforcement learning and action-chunking diffusion policies, a local one-step perturbation cost ratio satisfies both prespecified cross-task directional checks (ordering calibrated quantiles from 0.40 to 0.75) and reverses fixed-quantile failure on a non-terminating locomotion task by 622 points, while remaining comparable to fixed conservative quantiles on fall-prone and contact-sensitive tasks.
5. **Implication（1 句）**：These results show that compensating hidden delays for frozen policies requires cost-aligned single-age decisions rather than posterior averaging, offering a practical drop-in principle for networked control.

### Highlights

AJSE 不要求单独提交 Highlights（已确认）。

---

## 4. Section Outline

### 1. Introduction（5 段，严格“一段一核心、首尾句成链”，不含内部代号）

- **P1（Opening — 真实场景与研究空白）**：现代机器人与具身控制越来越多地将大型预训练策略（如离线强化学习与扩散策略）部署在远程服务器或云/雾端（`\cite{ichnowski2023fogros2,chen2024fogros2ls,chen2025fogros2plr}`），使时变、不可精确获知的网络时延进入实时控制回路（`\cite{falanga2019latency}`）；为每一种无线或跨网环境重新训练策略代价过高，因此需要面向**冻结策略**的推理期时延补偿层。*（尾句落点：如何在不改策略权重、且观测包无可靠时间戳的条件下补偿非平稳时延，仍是悬而未决的实际问题。）*
- **P2（Challenge — 现有范式的表面失败与反直觉悖论）**：现有两条路线均无法直接解决该问题：一类时延强化学习需要重训策略或假设部署时已知精确时延（`\cite{bouteiller2021random,wu2025dfbt,zhan2026dtcorl,wikman2026acda}`）；另一类不重训的推理期补偿或网络状态估计沿用“精确贝叶斯推断 + 后验平均”的直觉（`\cite{schenato2007foundations,yang2014optimal,liang2017linear}`）。然而我们在离线控制基准上发现一个反直觉现象：即便利用延迟确认（ACK）构造更精确的年龄后验，把多个候选年龄的动作做后验平均，其闭环控制回报反而不如零统计的“按顺序到达”启发式基线。*（尾句落点：对冻结非线性策略而言，更高的年龄推断精度并不自动带来更好的闭环控制。）*
- **P3（Root Cause & Lineage — 揭示三重机理并对接经典 Smith 预估器谱系）**：我们的机制诊断表明，这一背离源自三个耦合因素——跨年龄动作平均的非线性失真、低估与高估年龄之间的强烈代价不对称，以及慢遗忘估计器在时延突变时的惯性滞后。在经典线性控制中，Smith 预估器研究早已观察到时延失配方向对稳定性具有非对称影响，且工程上常“宁大勿小”采用时延上界（`\cite{smith1957closer,hocken1983mismatch,georges2006upper}`）；但现有研究未将其推广到隐藏年龄、延迟 ACK 与冻结非线性学习型策略，也缺乏依据任务代价结构选择保守程度的统一决策规则。*（尾句落点：解决隐藏年龄控制问题的关键，不在进一步平滑后验平均，而在构造与非对称误差代价对齐的单年龄决策规则。）*
- **P4（Our Solution — 核心方法与为何有效，指向 Figure 1）**：基于分段线性非对称损失下分位数是最优点决策的统计理论（`\cite{gneiting2011making,gneiting2011quantiles}`），我们提出面向冻结策略的**快遗忘离散风险率后验 + 单年龄上分位数决策框架**（Figure 1）：先用快指数遗忘估计器与精确条件风险率后验消除切换滞后，再只选取单个 $\alpha$-上分位数年龄执行动力学前向状态重构；该规则在无时延下按构造与原策略逐位等价，在 $\alpha = 1$ 时严格退化为按顺序到达基线，并可通过局部 $\pm 1$ 步扰动代价比 $\hat{\alpha} = c_{\text{under}}/(c_{\text{under}} + c_{\text{over}})$ 诊断任务所需的保守程度。*（尾句落点：单一分位数参数把动作平均消除、切换响应加速与任务风险不对称统一到同一个轻量推理包装层中。）*
- **P5（Evidence Summary & Contributions — 简要证据与 3 条可验证贡献）**：在 4 个连续控制与操作任务（横跨单步 IQL 与动作分块 Diffusion Policy）及 5 条实测 5G/WiFi 网络延迟轨迹上的预注册留出验证支持上述机制与方法。贡献清单（每条至多 1 个核心量化事实，不重复摘要）：
  1. **机制剖析**：揭示并分离冻结策略在隐藏年龄下“推断更准却控得更差”的三重机理（动作平均、非对称年龄误差代价与估计器惯性），并通过分布外状态诊断刻画与真实年龄上界的剩余差距；
  2. **统一决策框架**：提出快遗忘精确风险率后验与单年龄上分位数规则（$\alpha=1$ 统一按顺序到达基线），配合局部代价比校准协议，将经典 Smith 预估器“宁旧勿新”经验推广至隐藏年龄与冻结学习策略；
  3. **多架构与实测网络验证**：在留出策略种子、4 项跨动力学任务及实测 5G/WiFi 轨迹上完成预注册验证，证明单年龄分位数规则显著优于后验平均，且局部代价比在全部 4 个任务上满足预注册方向性预测（实证排序 0.40 < 0.50 < 0.65 < 0.75）并扭转了非终止任务的固定分位数失效。

### 2. Related Work（3 个紧凑主题，每主题遵循“范围 → 代表工作 → 与本文缺口 → 精确区别”）

- **2.1 Delay-aware reinforcement learning（需重训或已知时延的 RL）**：状态增广（`\cite{bouteiller2021random,nath2021revisiting}`）、世界模型与信念预测（`\cite{karamzade2024world,karamzade2026random,wu2025dfbt}`）、离线时延鲁棒 RL（`\cite{zhan2026dtcorl,zhao2026orbit}`）、保守等效常时延转换（`\cite{lee2025conservative}`）以及不可观测随机时延交互层（`\cite{wikman2026acda}`）。精确区别：上述工作需修改策略结构或重新训练策略，或假设部署时已知精确观测时延；本文保持离线策略权重与接口完全冻结，专注隐藏观测年龄的推理期决策。
- **2.2 Inference-time compensation for frozen policies（冻结策略推理期补偿）**：面向异步动作块流/扩散策略的 Real-Time Chunking（`\cite{black2025rtc}`）、预训练多智能体策略的解耦滤波补偿（`\cite{mednikov2026ddc}`）以及结合常数 Smith 预估器的深度 RL 补偿（`\cite{wafi2026smith}`）。精确区别：现有推理期方法主要面向已知推理/常时延或已对齐观测流；本文聚焦**无时间戳、非平稳隐藏观测年龄**下的贝叶斯推断—闭环控制背离及其决策层修复。
- **2.3 Classical dead-time mismatch, timestamp-free networked estimation, and asymmetric decision theory（经典控制与决策论渊源）**：Smith 预估器与时延失配不对称分析（`\cite{smith1957closer,hocken1983mismatch,normeyrico2008deadtime,feliu2024adaptive}`）、网络演算上界补偿（`\cite{georges2006upper}`）、有损网络 ACK 信息结构与无时间戳随机时延最优滤波（`\cite{schenato2007foundations,yang2014optimal,liang2017linear}`）、信息年龄（`\cite{yates2021aoi}`），以及非对称损失下分位数最优性定理（`\cite{gneiting2011making,gneiting2011quantiles}`）与右删失生存估计（`\cite{kaplan1958nonparametric,dempster1977em}`）。精确区别：线性高斯二次型（LQG）体系中对称代价使条件均值估计与分离定理成立，而本文证明在非线性冻结策略下条件均值/动作平均失效，并借 Gneiting 分位数决策论将 Hocken 等人的线性失配洞察定量推广到隐藏年龄的非线性学习控制。

### 3. Problem Formulation and Method（模块清晰，每节按“动机 → 设计 → 技术优势”展开）

- **3.0 Overview**：两句界定部署场景 + 一句核心思想 + 指向 **Figure 1** + 各小节导览。
- **3.1 Hidden-age networked deployment interface（信息边界与可行上界）**：
  - *动机*：云端/跨网策略执行时，应用层读到最新到达观测但缺乏可靠源时间戳，仅能从延迟 $\ell = 1$ 步的传输层 ACK 获知历史包的生成与送达步。
  - *设计*：形式化通道模型（`DelayedObservationChannel`）、保留已确认最新生成步 $G_t$、基于观测内容变化的二分支约束：观测未变化时精确锁定当前年龄 $a_t = \min(D_{\max}, t - G_t)$；观测变化时给出严格可行年龄上界 $K_t = \min(D_{\max}, t - G_t - 1)$。指出无时延（$d_t \equiv 0$）时因 $a_t \equiv 0$ 跳过动力学展开，**按构造保证与原策略逐位一致**（作为结构性质陈述，不夸大为实验亮点）。
  - *优势*：严格隔离特权信息，且“按顺序到达”基线直接由 $K_t$ 给出，成为零统计参照。
- **3.2 Fast-decaying delay estimation and exact discrete-hazard age posterior（快遗忘估计与精确风险率后验）**：
  - *动机*：旧式无条件 CDF 截断后验丢弃了“较新包在 $t-1$ 步前尚未到达”的逐包存活信息，导致分布全变差误差高达 0.33–0.66；同时长遗忘窗口（$\tau = 48$）在非平稳切换后残留旧分布质量，导致持续低估。
  - *设计*：滑动记忆窗口内采用指数遗忘（权重 $\exp(-(t-g)/\tau)$，默认锁定 $\tau = 12$）的右删失 EM 时延分布估计 $q_t(d)$（`\cite{dempster1977em,kaplan1958nonparametric}`）；在观测变化事件下，利用离散风险率 $h_t(k) = q_t(k)/\sum_{j \ge k} q_t(j)$ 给出条件到达后验 $P(a_t = k \mid \text{change}, a_t \le K_t) \propto h_t(k)\prod_{j < k}(1 - h_t(j))$，并写出关键的**望远镜化简性质**：存活因子逐项相消，归一化后精确化简为可行区间上的截断分布 $p_t(k) \propto q_t(k)\mathbf{1}[k \le K_t]$（无质量时退回均匀分布）。
  - *优势*：在窗口内独立同分布假设下是精确贝叶斯后验（与仿真经验分布的全变差误差从 0.33–0.66 降至 $\le 0.003$），同时揭示为何慢遗忘 $q_t$ 会经由截断归一化直接放大低估偏置，而快遗忘 $\tau = 12$ 可迅速跟踪突变。
- **3.3 Single-age cost-asymmetric upper-quantile decision rule（单年龄上分位数决策规则）**：
  - *动机*：即使后验 $p_t(k)$ 准确，跨年龄动作平均 $\sum_k p_t(k)\pi(\hat{s}_k)$ 会把不同相位动作混合成无效折中（M1），而单年龄众数（MAP）在随机时延下仍频繁低估年龄（M2）。
  - *设计*：对可行后验累计分布 $F_t(k) = \sum_{j=0}^{k} p_t(j)$，选定单一年龄 $k_t(\alpha) = \inf\{k \in \{0,\dots,K_t\} : F_t(k) \ge \alpha\}$（$\alpha \in (0, 1]$，严格定义 $\alpha = 1$ 取 $K_t$）。仅用该单一选定年龄，经 $M = 5$ 成员增量动力学集成展开重建状态并输入冻结策略（单步 IQL 对 5 成员动作求均值；分块 Diffusion Policy 先对 5 成员重建状态求均值，维持 `obs_horizon=2` 历史队列并按 `act_horizon=8` 重规划，保证 $\alpha = 1$ 时两类架构均与按顺序到达逐位一致）。
  - *优势*：由非对称分段线性损失 $L(k, \hat{k}) = c_{\text{under}}(k - \hat{k})_+ + c_{\text{over}}(\hat{k} - k)_+$ 的贝叶斯最优性（`\cite{gneiting2011quantiles}`），最优单点年龄恰为 $\alpha^* = c_{\text{under}}/(c_{\text{under}} + c_{\text{over}})$ 分位数；该单一参数同时涵盖高风险保守决策、离散间隔支撑下的类 MAP 精准选点（避开空白间隔）以及 $\alpha = 1$ 时的按顺序到达边界，彻底消除动作平均失真。
- **3.4 Local cost-ratio calibration protocol（局部代价比校准协议）**：
  - *动机*：固定保守分位数 $\alpha = 0.90$ 适用于易失稳任务，但在无终止任务上可能因高估代价大于低估代价而过度保守。
  - *设计*：在独立校准种子（`seed 101–102`）的固定内点时延（$d \in \{2, 4\}$，保证首包到达后 $\pm 1$ 偏移 0% 截断）上，以评估期特权扰动年龄 $a_{\text{true}} + \delta$（$\delta \in \{-1, 0, +1\}$；对 DP 在首包后每步施加偏移以保持 `obs_horizon=2` 历史帧时间一致）测得单步低估代价 $c_{\text{under}}^{(s)} = \max(0, \bar{J}_s(0) - \bar{J}_s(-1))$ 与高估代价 $c_{\text{over}}^{(s)} = \max(0, \bar{J}_s(0) - \bar{J}_s(+1))$，两场景等权平均后取格点值 $\hat{\alpha} = \operatorname{round}_{0.05}(\operatorname{clip}_{[0.10, 0.95]}(\bar{c}_{\text{under}}/(\bar{c}_{\text{under}} + \bar{c}_{\text{over}})))$，再在独立留出种子（`seed 103–105`）与全新平移评测种子（`+10,000,000`）上验证。
  - *优势*：零可调自由度，直接将控制对象的动力学不对称性映射为分位数水平，并清晰界定局部 $\pm 1$ 诊断与全局最优值之间的边界。
- **3.5 Benchmarks, baselines, and statistical protocol（实验平台、基线与统计口径）**：
  - 4 个主任务：MuJoCo IQL（Hopper、Walker2d、HalfCheetah，`max_delay=32`，Minari `medium-v0`，`\cite{todorov2012mujoco,kostrikov2022iql,younis2026minari}`）+ ManiSkill3 Diffusion Policy（StackCube，`max_delay=8`，`obs_horizon=2`，`act_horizon=8`，主端点 `mean_success_occupancy` pp，`\cite{chi2023diffusion,tao2025maniskill3}`）；5 条实测网络轨迹（3 条 PAM 2025 5G 运营商轨迹 + 2 条实测 WiFi 轨迹，50 ms 控制周期，原生与 4× 加速，`\cite{chen2025pam5g}`）。
  - 核心对比方法：`Direct`（无补偿直连）、`Posterior-Avg`（遗留慢遗忘与快遗忘多候选年龄平均）、`MAP-Single`（单年龄众数）、`In-Order`（零统计按顺序到达上界）、`Upper-Quantile`（固定 $\alpha = 0.90$ 与代价比校准 $\hat{\alpha}$）以及特权上界 `Oracle-Age`（同动力学模型 + 真实年龄）。
  - 统计方法：全部对比均在相同硬件（Tesla T4）上逐回合配对执行；采用先抽训练种子、再抽配对回合的 10,000 次配对层次 bootstrap 95% 区间（随机种子 `20261124`），结合预注册 Rüger 多重检验（`\cite{ruger1978maximale}`）与预设无害门槛（MuJoCo：$\max(100, 0.03\bar{R}_{\text{clean}})$；StackCube：$3.0\text{ pp}$）。

### 4. Results（按故事逻辑排序，采用结论式小标题；每段主结论优先、数字克制、精确明细进表）

- **4.1 Accurate Bayesian age inference degrades closed-loop control through three coupled mechanisms**
  - *支撑图/表*：**Figure 2**（三联机制图：a. 推断命中率 vs. 闭环回报反差；b. $\pm 1/\pm 2$ 步偏移非对称代价曲线；c. 遗忘时间常数 $\tau$ 突变后滞后对比）、**Figure 3**（分布外部署状态 16 步误差诊断图）、**Table 1**（诊断指标摘要）。
  - *核心段落与关键数字*：
    - P1（反直觉现象）：精确风险率后验显著降低了后验全变差误差（长时延下从 0.33–0.66 降至 $\le 0.003$），且在所有随机时延场景中 MAP 命中率均大幅高于按顺序到达（IID 87% vs. 68%；Markov 75% vs. 63%；OOD 变点 72% vs. 48%）；但在 Hopper 5-seed 闭环控制中，基于同一后验的动作平均法却大幅落后于按顺序到达（Markov −985 [−1,270, −686]；OOD 变点 −413 [−664, −178]），而右删失项本身在长时延控制上未带来可辨回报增益（三长时延场景区间均跨零）。
    - P2（机理 M1 — 动作平均失真）：固定使用同一风险率后验（$\tau = 48$），仅把多候选年龄动作平均替换为单年龄 MAP 选择，就在 5-seed 合并评测中显著挽回回报（固定 8 步时延 +947 [391, 1,470]；OOD 支撑偏移 +432 [229, 636]），直接隔离出动作平均的破坏作用。
    - P3（机理 M2 — 代价不对称与过度高估界限）：在首包到达后施加无截断年龄偏移，低估 1 步比高估 1 步多损失 **1,736 回报** [−2,024, −1,432]（固定 2 步时延）与 **1,381 回报** [−1,815, −866]（漂移时延）；但高估 2 步时性能也急剧下跌（固定 2 步时延降至 949），说明决策应“适度偏旧”而非盲目取最大。
    - P4（机理 M3 — 估计器惯性，附 OOD 状态残差说明）：在突变后的 60 步过渡窗内，$\tau = 48$ 使 MAP 命中率跌至 36%–37%、MAP 平均偏差达 −3.3 步（低分位数 $\alpha = 0.6$ 偏差 −2.98 步），而快遗忘 $\tau = 12$ 将 MAP 命中率拉回 67%–69%、MAP 偏差收窄至 −0.2 至 +0.05 步（$\alpha = 0.6$ 偏差 −0.14 步），且不损害平稳场景。收尾简要交代与真实年龄上界的剩余差距（**Figure 3**）：离线与无时延下 16 步开环动力学误差极小（MSE 0.0057–0.0060），但在时延控制提前摔倒前 32 步内急剧放大 13–21 倍（0.080–0.128），与状态偏离训练分布（$\|z\|_2$ p95 由 4.6 升至 6.7–6.9）伴生。

- **4.2 Single-age upper-quantile control resolves all three mechanisms on held-out locomotion policies**
  - *支撑图/表*：**Figure 4**（a. 四阶机制拆解阶梯图；b. Hopper 留出种子上各随机时延场景绝对回报与 oracle 差距补回）、**Table 2**（Hopper 留出 12 场景与四阶拆解结果，完整 12 场景与拆解明细见附录 Table B1）。
  - *核心段落与关键数字*：
    - P1（选参锁定与机制呼应）：在独立选参种子（`101–102`）的 $3 \times 3$ 网格中，预注册可行性过滤自然淘汰全部 $\alpha = 0.60$ 组合（印证低估代价惨重），锁定 $\tau = 12, \alpha = 0.90$。
    - P2（留出四阶拆解）：在留出种子（`103–105`）上，从旧平均法到本方法的四步演进清晰验证每一环节：① 快遗忘（$\tau: 48 \to 12$）改善突变与切换（Markov +304、OOD 变点 +255），却加重固定时延下的动作平均损失（−486 至 −725）；② 切换单年龄 MAP 立刻消除固定时延损失（+614 至 +1,464），但在随机时延上因偏新而掉分（分布内变点 −353）；③ 切换至 $\alpha = 0.90$ 上分位数在五项随机时延上大幅跃升（+487 至 +831），并在 OOD 支撑偏移上进一步增加 +99（该场景在单年龄 MAP 步已提升 +379）。
    - P3（预注册主结果）：在留出种子上，单年龄上分位数满足全部预注册检验：相对按顺序到达在 2/4 个重点压力场景显著提升（漂移时延 **+323** [90, 568]；OOD 变点 **+324** [31, 616]），全部 6 个随机场景点估计均为正，全部 12 场景无一显著退化，固定与无时延下逐位一致，补回 34%–70% 的按顺序到达至真实年龄差距；相对旧后验平均法在 3/4 个重点场景显著胜出（Markov **+1,133** [713, 1,510]、OOD 支撑偏移 **+383** [135, 663]、OOD 变点 **+837** [539, 1,120]）。

- **4.3 Fixed-quantile deployment generalizes to measured 5G/WiFi traces and transfers across tasks and architectures, while revealing non-terminating boundaries**
  - *支撑图/表*：**Figure 5**（a. 实测 5G/WiFi trace 原生与 4× 加速配对差值图；b. 跨任务固定 $\alpha = 0.90$ 迁移与相对增益谱系图）、**Table 3**（实测网络 trace 与跨任务/跨架构主结果表）。
  - *核心段落与关键数字*：
    - P1（实测 5G 与 WiFi 网络轨迹）：在不重调任何参数的前提下，Hopper 5-seed 在 5 条真实轨迹上全部通过外部验证：原生与 4× 档均大幅超越无补偿直连（**+864** [752, 978] 与 **+2,182** [2,010, 2,340]），在 4× 高压档大幅超越旧后验平均法（**+935** [817, 1,046]；原生档亦高出 +347），10 个轨迹×缩放组合无一触发无害红线；整体与按顺序到达持平（原生 −26、4× −8，单条高乱序轨迹 `5g_tmobile_x4` 达 +262 [100, 426]），原因在于 5 条原生轨迹中有 4 条（3 条 5G 与本地 WiFi 网关）82.6%–99.6% 的步数为零时延（p95 $\le 1$ 步），此时两种单年龄规则几乎重合。
    - P2（跨任务与跨架构零重调参迁移 — Walker2d 与 Diffusion Policy StackCube）：将同一锁定的 $\tau = 12, \alpha = 0.90$ 零调参迁移到 Walker2d（IQL）与 StackCube（8 步动作块 Diffusion Policy），均未触发任何无害或退化红线，呈现“相对按顺序到达安全持平且倾向正向、相对直连与平均法保持优势”：Walker2d 4 重点场景合并相对按顺序到达为 +156 [15, 300]（OOD 支撑偏移 +295 [22, 581]），相对旧平均法为 +445 [196, 681]；StackCube 3 重点场景合并相对无补偿直连提升 **+10.59 pp** [3.81, 17.26]，相对按顺序到达为 +1.81 pp [0.19, 3.57]（OOD 变点显著提升 **+3.99 pp** [0.31, 8.59]），且与真实年龄上界仅差 0.44 pp。
    - P3（机制边界 — 无终止任务 HalfCheetah）：在不会摔倒的 HalfCheetah 上，固定 $\alpha = 0.90$ 相对按顺序到达的归一化增益遵循预注册排序（HalfCheetah **0.59%** < Walker2d **2.56%** < Hopper **7.74%**），但相对旧后验平均法显著落后 **−342** [−510, −193]（按顺序到达本身落后平均法多达 533–972），精准暴露出固定“宁旧勿新”在无终止动力学上的适用边界——为下一节代价比校准提供直接动因。
    - P4（收尾稳健性与延迟注记）：简要说明 PickCube 因直连成功率已近天花板而缺乏分辨力（详情入附录），并报告 T4 实测推理耗时：IQL 上每步中位延迟 3.1–15.8 ms（与 `full_hazard` 基本持平，无时延旁路仅 1.3 ms）；Diffusion Policy 上每步动力学展开中位 2.9–9.5 ms，相对单次 8 步扩散重规划（p95 ≈ 773–808 ms）占比极低。

- **4.4 Local cost-ratio calibration aligns conservatism across tasks and reverses the non-terminating failure**
  - *支撑图/表*：**Figure 6**（a. 4 个任务的局部 $\pm 1$ 低估/高估代价与校准 $\hat{\alpha}$ 谱系图；b. 4 个任务留出种子与新评测种子上 $\hat{\alpha}$ vs. 固定 $0.90$ vs. 旧平均法的配对森林图）、**Table 4**（四任务代价比校准与独立留出验证汇总表）。
  - *核心段落与关键数字*：
    - P1（四任务代价比谱系与预注册方向性检验全通过，如实交代后续实验性质）：该校准验证是在观察到固定 $\alpha=0.90$ 在 HalfCheetah 上失效之后提出的预注册后续研究，为杜绝数据窥探，严格采用独立校准种子（`101–102`）锁定 $\hat{\alpha}$ 后在独立留出种子（`103–105`）与全新平移评测种子（`+10,000,000`）上验证。首包门控 $\pm 1$ 偏移均实现 0% 截断，确定性公式给出的 $\hat{\alpha}$ 满足两项预注册方向性检验（$\hat{\alpha}_{\text{HalfCheetah}} < \min(\hat{\alpha}_{\text{Walker2d}}, \hat{\alpha}_{\text{Hopper}})$ 且 $0.40 < \hat{\alpha}_{\text{StackCube}} \le 0.75$），实证排序为：**HalfCheetah 0.40**（低估 282.5 < 高估 385.4）< **StackCube 0.50**（13.54 pp vs. 13.06 pp，双向几乎对称）< **Walker2d 0.65**（3,423.5 vs. 1,903.8）< **Hopper 0.75**（2,323.7 vs. 820.5）。
    - P2（HalfCheetah 留出扭转 — 核心确证）：在独立留出种子（`103–105`）与全新平移评测种子上，采用校准分位数 $\hat{\alpha} = 0.40$ 后，HalfCheetah 相对固定 $\alpha = 0.90$ 暴涨 **+622** [485, 762]，相对按顺序到达提升 **+609** [451, 765]，并且**显著反超旧后验平均法 `full_hazard(48)` +177 [28, 331]**（相对同遗忘速度 `full_hazard(12)` 亦为正 +162 [−22, 341]），彻底扭转固定 0.90 的失效。
    - P3（其余三任务留出对比 — 优势与诚实边界）：在 Walker2d 与 StackCube 留出测试中，校准后的单年龄分位数同样显著优于旧后验平均法（Walker2d `uq(0.65) − full_hazard(48)` **+351** [120, 561]；StackCube `uq(0.50) − full_hazard(24)` **+3.01 pp** [0.19, 5.95]，固定 `uq(0.90) − full_hazard(24)` 更高达 **+4.82 pp** [1.65, 7.95]），且 4 个任务全部通过无时延逐位门控与无害检查。但在易摔倒或接触敏感的三项任务上，局部 $\pm 1$ 校准值 $\hat{\alpha}$ 相对固定 0.90 点估计均略为负且区间跨零（Hopper −97 [−210, 13]；Walker2d −182 [−453, 80]；StackCube −1.81 pp [−5.61, 2.04]），提示局部单步线性比值适合作为“是否应降低 $\alpha$”的诊断，而在存在大偏移非线性悬崖的任务上保留较高保守度（如 0.90）更为稳健。

### 5. Discussion and Limitations

- **5.1 New understanding（核心认知重申）**：把全文结果收束到单一主线——隐藏观测年龄下的推理期控制不是纯推断问题，而是非对称决策问题；单年龄分位数选择同时消除了动作平均失真与误差方向失配。
- **5.2 Positioning relative to prior work（与经典控制和最新 RL 的精确对话）**：
  - 相对经典 Smith 预估器（`\cite{smith1957closer,hocken1983mismatch,georges2006upper}`）：我们把线性系统下“宁大勿小”的工程经验，在无时间戳隐藏年龄与冻结非线性学习策略上给出了精确的贝叶斯风险率后验与分位数决策表述；
  - 相对网络控制无时间戳滤波（`\cite{schenato2007foundations,yang2014optimal,liang2017linear}`）：阐明为何 LQG 下的条件均值最优性在非线性策略下失效；
  - 相对延迟 RL 与近期推理期包装器（`\cite{wu2025dfbt,zhan2026dtcorl,wikman2026acda,black2025rtc,mednikov2026ddc}`）：本文不要求重训或改动策略接口，且可与动作块异步执行互补。
- **5.3 Practical deployment takeaways（工程部署指引）**：对具有摔倒或安全终止风险的任务，默认使用高分位数（如 $\alpha = 0.90$、快遗忘 $\tau = 12$）即可获得安全、低延迟且显著优于后验平均的补偿；对无终止、平稳跟踪类任务，通过一次低成本局部 $\pm 1$ 代价比检测即可判定是否需要调低 $\alpha$。
- **5.4 Limitations and scope（按作者要求简短客观、界定为范围边界，不在正文堆砌弱项数据）**：
  1. *Local linear calibration scope*：局部 $\pm 1$ 步偏移测得的代价比会低估随机时延大误差下的非线性摔倒/失稳代价，因此易摔倒或接触敏感任务上的校准 $\hat{\alpha}$ 略低于固定 0.90（区间均含 0）；多步非对称代价估计留待未来工作。
  2. *Task headroom vs. in-order fallback*：在 Walker2d、StackCube 主测试以及以 0–1 步短时延为主的原生网络轨迹上，固定上分位数相对按顺序到达表现为安全持平而非全面显著超越（因为后者本身已是 $\alpha = 1$ 的强特例边界）。
  3. *Simulation and ACK channel assumptions*：实验全部在 MuJoCo 与 ManiSkill3 仿真环境完成，并假设延迟确认通道为固定 1 步且无丢失；面向真实物理机器人与有损反向 ACK 通道的硬件部署是下一步工作。
  4. *Dynamics accuracy under out-of-distribution states*：与真实年龄上界之间的残余差距伴随接近失稳的分布外状态模型误差增大，说明结合在线自适应世界模型有望进一步逼近无时延性能。

### 6. Conclusion & Mandatory Declarations

- **Conclusion**：1 段精炼收束问题、突破点、最硬核的跨任务/实测网络证据与核心启示。
- **Declarations（AJSE / `sn-jnl` 强制项）**：Funding、Conflict of interest / Competing interests、Ethics approval and consent to participate、Consent for publication、Data availability、Materials availability、Code availability、Author contribution。

### Appendix / Supplementary Information

- **S1. Exact hazard posterior derivation & telescoping proof**（离散风险率后验命题、存活因子相消推导与仿真 TV 对比表）
- **S2. Full per-scenario benchmark tables & secondary manipulation metrics**（Hopper 12 场景、Walker2d 8 场景、HalfCheetah 5 场景、StackCube 次端点 `success_at_end_rate` / `success_once_rate` / `mean_post_change_success_occupancy`、5 条实测网络轨迹逐条明细）
- **S3. Reproducibility & implementation details**（超参、训练/评测种子划分、配对 bootstrap 与预注册多重检验规则、硬件与软件栈；**StackCube 复现说明严格按任务书第 1.4 节仅写一句**：“*The StackCube dynamics models were trained on replayed official ManiSkill demonstrations.*”，附验证单步/8 步 MSE 汇总表）
- **S4. Auxiliary diagnostics**（PickCube 指标饱和核验表、完整 GPU 延迟 `p50/p95` 表、5 条实测网络轨迹分布审计表）

---

## 5. Figures and Tables

> **分工约定（按任务书第 5 节）**：全部插图由 **Claude** 依据下表内容与数据文件绘制（框架图采用 FigGenie / PowerPoint、顶会配色、几乎不放文字、不放解释句与数字；数据图由脚本从已提交 CSV 直接生成）。正文写作阶段使用 `Figure N` 占位。

### Main Figures（6 张，建议由 Claude 绘制）

| Figure | Content & Visual Spec | Exact Source File(s) |
|---|---|---|
| **Figure 1** | **Framework & key-idea overview（主框架/预告图）**：左栏展示云端冻结策略 + 无时间戳观测 + 延迟 ACK 回路；中栏用灰白弱化常规“后验动作平均（混叠失效）”，用高亮色突出本文核心创新——“快遗忘离散风险率后验 → 单年龄 $\alpha$-上分位数选点（$\alpha=1$ 为按顺序到达，$\alpha$ 由代价比决定）→ 单年龄动力学前向重构 → 冻结策略（IQL / DP）”。严格遵循 SKILL §6：仅短名词标签与色块箭头，**不放解释性句子与数字**。 | 概念图（对应 `src/dt_corl_delay/delay_belief.py`、`upper_quantile.py`、`controllers.py`、`maniskill_diffusion.py`） |
| **Figure 2** | **Three-mechanism diagnostic panel on Hopper（三联机制图）**：(a) 推断命中率（MAP vs. In-Order）与闭环回报对比的剪刀差（突出“推得更准、控得更差”）；(b) 首包后年龄偏移 $\delta \in \{-2,-1,0,+1,+2\}$ 收益曲线（清晰呈现 $-1$ 悬崖与 $+2$ 下滑的碗形不对称）；(c) 突变后 60 步窗口内 $\tau \in \{8, 12, 24, 48\}$ 的 MAP 命中率与平均偏差。 | `docs/revision/notes/P2a_decision.md` §2（`age_error_direction.py`）、`results/revision/T6/paired_hopper.csv`、`results/revision/E1/offset_summary/absolute.csv`、`results/revision/E1/offset_summary/paired.csv`、`results/revision/E2/discussion/estimator_quantile_sweep_seed101_8ep.txt` |
| **Figure 3** | **Deployment-state dynamics error diagnostic（分布外状态诊断图，紧凑单栏/双联，`figures/fig3_ood_diag.pdf`）**：对比离线数据、无时延在线、8/16 步时延全回合与提前终止前 32 步的 16 步开环状态 MSE 及归一化状态范数 $\|z\|_2$ p95，直观解释为何长时延下连真实年龄上界也无法达到无时延回报。 | `results/revision/E2/dm4prime/open_loop_mse.csv`、`results/revision/E2/dm4prime/step_metrics.csv`、`results/revision/E2/dm4prime/report.md`、`results/revision/E1/dynamics/dynamics_horizon_mse.csv` |
| **Figure 4** | **Four-stage decomposition and held-out Hopper performance（核心机制拆解与留出主图，`figures/fig4_hopper_holdout.pdf`）**：(a) 留出种子上四阶演进配对增益阶梯/森林图（`full_hazard(48)` → `full_hazard(12)` → `ack_map(12)` → `upper_quantile(12, 0.90)`），按固定时延与随机压力场景分组；(b) 6 个随机时延场景的绝对回报对比柱状/哑铃图（`Direct`、`Posterior-Avg(48)`、`In-Order`、`Upper-Quantile(12, 0.90)`、`Oracle-Age`）。 | `results/revision/E3/decomposition.csv`、`results/revision/E3/absolute.csv`、`results/revision/E3/paired.csv` |
| **Figure 5** | **Real-network replay and fixed-quantile cross-task transfer（实测网络与固定分位数迁移双联图，`figures/fig5_transfer.pdf`）**：(a) 5 条实测 5G/WiFi 轨迹在原生与 4× 加速下的配对回报差森林图（`Upper-Quantile` vs. `Direct`、`Posterior-Avg(48)`、`In-Order`，含零线与 −100 无害带）；(b) 固定 $\alpha=0.90$ 跨任务对比（左子图：Hopper / Walker2d / HalfCheetah 归一化增益递减柱图 + HalfCheetah 相对平均法为负；右子图：StackCube 重点场景成功占用率对比）。 | `results/revision/E5/paired_by_scale.csv`、`results/revision/E5/paired_by_trace.csv`、`results/revision/E4/pooled.csv`、`results/revision/E4/decision.json`、`results/revision/StackCube_v2/main/absolute.csv`、`results/revision/StackCube_v2/main/pooled.csv` |
| **Figure 6** | **Cross-task cost-ratio calibration spectrum and held-out reversal（全篇高潮图：四任务代价比谱系与留出检验，`figures/fig6_calibration.pdf`）**：(a) 4 个任务（HalfCheetah、StackCube、Walker2d、Hopper）的局部 $\pm 1$ 低估/高估相对代价条与对应锁定 $\hat{\alpha}$ 阶梯（0.40 < 0.50 < 0.65 < 0.75，横跨 IQL 与 DP）；(b) 独立留出种子+新评测种子上的配对差森林图（分 MuJoCo Return 与 StackCube pp 两子面板，突出 HalfCheetah **+622** 扭转与全部四任务相对旧平均法均显著为正）。 | `results/revision/E6/calibration/costs.csv`、`results/revision/StackCube_v2/e6/calibration/scene_costs.csv`、`results/revision/E6/holdout/pooled.csv`、`results/revision/StackCube_v2/e6/holdout/pooled.csv` |

### Main & Supplementary Tables

| Table | Location | Content | Source File(s) |
|---|---|---|---|
| **Table 1** | Main §4.1 | 机制诊断汇总：推断精度 vs. 控制回报剪刀差、$\pm 1/\pm 2$ 偏移配对差、遗忘速度扫描与单年龄 MAP 消融 | `docs/revision/notes/P2a_decision.md`、`results/revision/T6/paired_hopper.csv`、`results/revision/E1/offset_summary/paired.csv`、`results/revision/E2/discussion/estimator_quantile_sweep_seed101_8ep.txt`、`results/revision/E3/paired.csv` |
| **Table 2** | Main §4.2 | Hopper 留出种子（`103–105`）核心结果与四阶拆解（6 随机场景 + 固定时延汇总，含绝对回报、95% CI 与 oracle 差距补回比例） | `results/revision/E3/absolute.csv`、`results/revision/E3/paired.csv`、`results/revision/E3/decomposition.csv` |
| **Table 3** | Main §4.3 | 固定 $\alpha=0.90$ 外部与跨任务验证汇总：实测 5G/WiFi 轨迹（原生 & 4×）、Walker2d、StackCube（DP，pp）与 HalfCheetah 边界 | `results/revision/E5/paired_by_scale.csv`、`results/revision/E4/pooled.csv`、`results/revision/E4/decision.json`、`results/revision/StackCube_v2/main/pooled.csv`、`results/revision/StackCube_v2/main/paired.csv` |
| **Table 4** | Main §4.4 | 统一四任务代价比校准（seed 101–102）与独立留出检验（seed 103–105，新评测种子）汇总表（含 $\bar{c}_{\text{under}}$、$\bar{c}_{\text{over}}$、$\hat{\alpha}$ 及相对 0.90、旧平均法、快遗忘平均法与按顺序到达的配对差与 95% CI） | `results/revision/E6/calibration/costs.csv`、`results/revision/StackCube_v2/e6/calibration/calibration.json`、`results/revision/E6/holdout/pooled.csv`、`results/revision/StackCube_v2/e6/holdout/pooled.csv` |
| **Tables S1–S5** | Appendix | S1 精确风险率后验 vs. 旧 CDF 后验 TV 误差与 E2 选参网格全表；S2 各任务逐场景全量绝对与配对表（含 StackCube 次端点）；S3 实测 5G/WiFi 轨迹延迟分布审计与逐轨迹结果；S4 StackCube 动力学重训验证 MSE 汇总与 PickCube 饱和核验；S5 Tesla T4 实测每步推理耗时（`p50/p95 ms`）表 | `docs/revision/REVIEW_2026-11-19.md` §1.2、`results/revision/E2/report.md`、`results/revision/E4/absolute.csv`、`results/revision/E5/trace_distribution.csv`、`results/revision/E5/paired_by_trace.csv`、`results/revision/StackCube_v2/retrain_report.md`、`results/revision/T6/timing.csv`、`results/revision/E4/timing.csv`、`results/revision/StackCube_v2/main/timing.csv` |

---

## 6. Terminology (Use Exactly)

全篇正文、图注、表头严格统一术语（遵循 SKILL §8 “先普通词、后标签，且正文尽量少用缩写”）：

| Concept | Use (Exact Term) | Never Use |
|---|---|---|
| 我们的主方法 | **upper-quantile age decision** / **single-age upper-quantile control**（表格简写 `UQ(τ, α)`，如 `UQ(12, 0.90)`、`UQ(12, α̂)`） | `T10`、`upper_quantile_a90`、`upper_quantile_calibrated`、`our proposed novel CADR` |
| 后验动作/状态平均基线 | **posterior averaging**（表格简写 `Post-Avg(τ)`，如 `Post-Avg(48)`、`Post-Avg(24)`、`Post-Avg(12)`） | `full_hazard`、`full_hazard_48`、`CADR-v1`、`legacy CADR` |
| 单年龄众数基线 | **MAP single-age control**（表格简写 `MAP(τ)`） | `ack_map_hazard`、`aggregation=map` |
| 按顺序到达基线 | **in-order arrival fallback** / **in-order baseline**（表格简写 `In-Order`） | `in_order_age`、`zero-stat heuristic`（混用多个名） |
| 无补偿直连基线 | **direct delayed control** / **uncompensated direct baseline**（表格简写 `Direct`） | `direct`（无上下文裸用） |
| 真实年龄特权上界 | **oracle-age upper bound**（表格简写 `Oracle-Age`） | `cadr_oracle_age`、`ground-truth CADR` |
| 局部代价比校准协议 | **local cost-ratio calibration**（校准值写作 $\hat{\alpha}$） | `E6`、`P2b-1`、`cadr_oracle_age_offset` |
| 精确条件年龄后验 | **discrete-hazard age posterior**（文中简述为 `hazard posterior`） | `T1 posterior`、`new posterior`、`censored-ACK breakthrough` |
| StackCube 主指标 | **mean success occupancy**（单位 **pp**，percentage points） | `occupancy`（首次不定义）、`success rate`（与 `success_once` 混淆） |
| 选参与留出划分 | **selection seeds**（2 seeds）与 **held-out seeds**（3 seeds）；**calibration seeds** 与 **held-out evaluation seeds** | `E2 seeds`、`E3 seeds`、`seed 101/102` 裸称不解释角色 |
| 真实网络回放 | **measured 5G and WiFi latency traces**（原生 **native** 与四倍加速 **4× scaled**） | `E5 traces`、`x4` 裸用 |
| 新颖性表述 | `we show`、`we quantify`、`we extend ... to`、`we introduce` | `first`、`novel`、`unprecedented`、`state-of-the-art`、`universal generalization` |

### `paperwrite/tools/readability_report.py` 建议 `LABELS` 列表（第 3 步可读性检查使用）

```python
LABELS = [
    "CADR", "IQL", "DP", "UQ", "MAP", "ACK", "EM", "OOD", "MSE",
    "LQG", "RL", "VLA", "DFBT", "DT-CORL", "ACDA", "RTC", "NCS",
    "Post-Avg", "In-Order", "Oracle-Age",
]
```

---

## 7. Claims to Avoid or Bound

1. **绝不使用“首次 / 新颖 / 前所未有（first / novel / unprecedented）”**：经典 Smith 预估器（`\cite{hocken1983mismatch,georges2006upper}`）早已揭示时延失配不对称性与上界补偿思想，Gneiting（`\cite{gneiting2011quantiles}`）已证明非对称损失下分位数最优性；本文定位为将其**推广并实证确立于隐藏观测年龄、延迟 ACK 与冻结非线性学习策略**。
2. **绝不把“删失 ACK（censored ACK）”作为主要卖点或写入标题**：Hopper 5-seed 消融明确显示 `full_hazard − no_censoring` 在全部三个长时延场景上 95% 区间均跨零（`results/revision/T6/report.md:41-44`）；右删失更新作为估计算法的标准组成如实交代，不夸大其独立控制贡献。
3. **绝不宣称固定 $\alpha = 0.90$“全面优于按顺序到达”或“无条件跨任务通用迁移”**：
   - 在 Hopper 留出种子上，相对按顺序到达恰好通过 2/4 重点场景（漂移与 OOD 变点），Markov 与 OOD 支撑偏移仅点估计为正；
   - 在 Walker2d、StackCube 主实验与原生 5G/WiFi 轨迹上，相对按顺序到达属于**安全持平（safe parity）**，显著优势主要体现在相对无补偿直连与后验平均法；
   - 在 HalfCheetah 上，固定 $\alpha = 0.90$ 显著落后后验平均法（−342），必须明确界定为**无终止动力学的机制边界**，并由此引出代价比校准的扭转结果。
4. **绝不宣称局部代价比校准 $\hat{\alpha}$ 在所有任务上都优于固定 $\alpha = 0.90$**：仅在固定 0.90 明显错配的 HalfCheetah 上实现大幅正向扭转（+622）；在 Hopper（−97）、Walker2d（−182）和 StackCube（−1.81 pp）上，局部 $\pm 1$ 校准值相对 0.90 点估计偏负（区间均含 0）。在 Limitations 中简短界定为“局部 $\pm 1$ 线性代价比是诊断是否应下调 $\alpha$ 的有效工具，在存在大误差非线性悬崖的任务上略低于最优保守度”。
5. **绝不声称“动力学模型误差导致了摔倒”或“模型误差是主要瓶颈”**：部署态诊断显示摔倒前 32 步 16 步误差放大 13–21 倍且状态 $\|z\|_2$ 显著偏离分布，但无时延唯一摔倒回合的 $\|z\|_2$ 也高达 6.95，因果方向不可逆推；只能表述为“模型误差与动作偏差在接近失稳的分布外状态中急剧放大并与提前终止伴生”。
6. **绝不把“无时延下逐位一致”写成惊人实验发现**：代码中年龄确定为 0 时直接调用原冻结策略，这是**按构造保证的设计性质**，通过无时延核验测试确认实现无误即可。
7. **绝不出现内部实验编号、PR 编号、或 StackCube 数据遗失与重训流程细节**：正文不提 E1–E6、P2a、T6、T10、数据丢失或等价检验未通过；StackCube 复现说明严格按任务书 §1.4 仅在附录写一句重新回放官方演示训练动力学模型，且不将 StackCube 混写为原双任务联合检验通过。

---

## 8. Evidence Map (Claim → Committed Repository File)

所有数值均已直接核对自仓库已提交文件（零缺失项）：

| Claim（主张与精确核对数值） | Committed Evidence File(s) | Status |
|---|---|---|
| **精确风险率后验消除旧 CDF 截断误差**：给定真实 $q$ 时，旧 Eq.(10) 全变差误差为 `0.065`（IID）、`0.332–0.444`（{3,5,7}）、`0.590–0.661`（{8,12,16}）；离散风险率后验降至 `≤ 0.003`（长时延 `0.000–0.001`） | `docs/revision/REVIEW_2026-11-19.md` §1.2；`scripts/revision/age_posterior_check.py` | Supported |
| **推断更准但闭环控制更差（反直觉悖论）**：风险率 MAP 命中率全面高于按顺序到达（IID `0.87` vs `0.68`；Markov `0.75` vs `0.63`；drifting `0.71` vs `0.42`；OOD 支撑偏移 `0.77` vs `0.42`；OOD 变点 `0.72` vs `0.48`）；但 5-seed Hopper 控制上 `full_hazard(48) − in_order` 显著为负（Markov `−985.5 [−1270.3, −686.2]`；OOD 变点 `−412.7 [−663.7, −177.5]`） | `docs/revision/notes/P2a_decision.md` §1–§2；`results/revision/T6/report.md`；`results/revision/T6/paired_hopper.csv` | Supported |
| **右删失项本身在 Hopper 长时延控制中无显著独立回报增益**：`full_hazard − no_censoring` 在 drifting (`+59.1 [−83.6, 189.2]`)、OOD support (`+2.5 [−123.6, 109.9]`)、OOD changepoint (`+16.5 [−116.4, 134.6]`) 均跨零 | `results/revision/T6/report.md` L41–44；`results/revision/T6/decision.json` | Supported |
| **机理 M1（动作平均失真）**：5-seed 合并下，仅把后验动作平均改为同一后验的单年龄 MAP（`ack_map_hazard(48) − full_hazard(48)`），在 `fixed_delay_8` 提升 `+946.6 [390.8, 1469.6]`，在 `ood_support_shift` 提升 `+432.3 [228.9, 635.7]` | `results/revision/E3/paired.csv` L46, L100；`docs/revision/notes/E3_review.md` §2 | Supported |
| **机理 M2（非对称年龄误差代价与 +2 边界）**：首包到达后施加偏移（Hopper seed 101/102），`R(−1) − R(+1)` 在 `fixed_delay_2` 为 `−1735.8 [−2023.8, −1431.7]`（1313 vs 3049），在 `drifting_to_long_delay` 为 `−1381.1 [−1814.6, −866.0]`（1728 vs 3109）；`R(−2) − R(+2)` 亦显著为负（`−416.2` 与 `−645.9`），且 `+2` 在 `fixed_delay_2` 跌至 `949` | `results/revision/E1/offset_summary/paired.csv`；`results/revision/E1/offset_summary/absolute.csv`；`docs/revision/notes/E1_review.md` | Supported |
| **机理 M3（慢遗忘估计器惯性）**：在 OOD 突变后 60 步窗内，`τ = 48` 使 MAP 命中率降至 `0.36–0.37`、MAP 偏差 `−3.3` 步（`α = 0.6` 均值偏差 `−2.98`）；`τ = 12` 将 MAP 命中率恢复至 `0.67–0.69`、MAP 偏差收窄至 `−0.2 至 +0.05` 步（`α = 0.6` 偏差 `−0.14`），且平稳 `iid_in_support` 命中率保持 `0.87`（vs `0.88`）不变 | `results/revision/E2/discussion/estimator_quantile_sweep_seed101_8ep.txt`；`docs/revision/notes/gemini_analysis_review.md` §2 | Supported |
| **分布外部署状态模型误差诊断（解释剩余 oracle 差距）**：Hopper 16 步开环 MSE 在离线 `medium-v0` 为 `0.0060`，无时延在线为 `0.0057`，`fixed_delay_8/16` 全回合为 `0.0066 / 0.0164`，但提前摔倒前 32 步升至 `0.0795 / 0.1280`（13–21×），同时状态 `‖z‖₂` p95 由 `4.63` 升至 `6.89 / 6.73` | `results/revision/E2/dm4prime/report.md`；`results/revision/E2/dm4prime/open_loop_mse.csv`；`results/revision/E2/dm4prime/step_metrics.csv`；`docs/revision/notes/E2_review.md` §2 | Supported |
| **Hopper 选参锁定（seed 101/102）**：9 组网格中 5 组通过 −300 可行性过滤，全部 3 组 `α = 0.60` 淘汰（最差 `τ=8, α=0.6` 达 `−1495.9`），预注册锁定 `τ = 12, α = 0.90`（4 重点场景均值 `+280.7`） | `results/revision/E2/selection.json`；`results/revision/E2/report.md`；`docs/revision/notes/E2_review.md` §1 | Supported |
| **Hopper 独立留出验证（seed 103–105，H1/H2/H3 全部通过）**：`UQ(12, 0.90) − In-Order` 在 `drifting` 为 `+323.3 [89.8, 568.1]`、`ood_changepoint` 为 `+323.6 [31.3, 616.5]`，全部 6 随机场景点估计为正、12 场景无显著退化、全部固定时延逐位差 `0.0`，补回 `34%–70%` oracle 差距；`UQ(12, 0.90) − Post-Avg(48)` 在 Markov `+1133.3 [713.3, 1510.2]`、OOD support `+383.3 [134.7, 663.1]`、OOD changepoint `+836.6 [538.5, 1119.7]` 显著胜出 | `results/revision/E3/paired.csv`；`results/revision/E3/absolute.csv`；`results/revision/E3/decision.json`；`docs/revision/notes/E3_review.md` | Supported |
| **Hopper 留出四阶机制拆解**：`Post-Avg(48) → Post-Avg(12)` 提升 Markov `+303.9`、OOD 变点 `+254.8`，加重固定 4/8/16 步损失 `−725.4 / −486.0 / −554.2`；`→ MAP(12)` 消除固定时延损失（`+1000.5 / +1464.3 / +613.9`）但随机变点掉分 `−352.8`；`→ UQ(12, 0.90)` 随机场景全面跃升（`+486.9` 至 `+830.5`） | `results/revision/E3/decomposition.csv`；`docs/revision/notes/E3_review.md` §4 | Supported |
| **实测 5G/WiFi 轨迹外部验证（Hopper 5-seed，全部通过）**：5 条轨迹等权 `UQ(12, 0.90) − Direct` 原生 `+864.2 [752.0, 978.4]`、4× `+2182.2 [2009.6, 2339.6]`；`UQ − Post-Avg(48)` 原生 `+347.1 [254.8, 451.5]`、4× `+934.7 [816.8, 1046.0]`；`UQ − In-Order` 原生 `−25.8 [−79.6, 24.9]`、4× `−8.3 [−63.1, 43.1]`（10/10 组合无害；`5g_tmobile_x4` 达 `+262.4 [100.5, 426.3]`） | `results/revision/E5/paired_by_scale.csv`；`results/revision/E5/paired_by_trace.csv`；`results/revision/E5/trace_distribution.csv`；`results/revision/E5/decision.json` | Supported |
| **Walker2d 固定 $\alpha=0.90$ 迁移（5-seed）**：安全持平（0 场景触发无害，固定 8 步逐位一致）；4 重点场景合并 `UQ − In-Order` 为 `+156.4 [14.6, 300.4]`（OOD support `+295.3 [21.5, 580.9]`；非重点 `changepoint_in_support` `+236.3 [86.3, 412.4]`）；`UQ − Post-Avg(48)` 合并 `+445.3 [195.6, 681.2]` | `results/revision/E4/pooled.csv`；`results/revision/E4/paired.csv`；`results/revision/E4/decision.json`；`docs/revision/notes/E4E5_interim_review.md` §2 | Supported |
| **HalfCheetah 固定 $\alpha=0.90$ 机制边界（5-seed）**：归一化增益排序成立（HalfCheetah `0.59%` < Walker2d `2.56%` < Hopper `7.74%`，无时延基准 `10,620.0 / 6,106.1 / 3,387.0`）；但 `UQ(0.90) − Post-Avg(48)` 4 重点场景合并显著为负 `−341.6 [−509.6, −192.9]` | `results/revision/E4/decision.json`；`results/revision/E4/pooled.csv`；`results/revision/E4/absolute.csv` | Supported |
| **StackCube（Diffusion Policy）重训质量与主实验（5-seed，1,100 回合）**：重训单步 MSE 均值 `0.01889`（上限 `0.02267`）、8 步 MSE 均值 `0.06219`（上限 `0.07392`），结构与误差门槛全过；主实验结论为安全持平（0 场景无害、无时延逐位一致），3 重点场景合并 `UQ(0.90) − Direct` `+10.59 pp [3.81, 17.26]`，`UQ − In-Order` `+1.81 pp [0.19, 3.57]`（`ood_changepoint` 显著 `+3.99 pp [0.31, 8.59]`），`Oracle − UQ` 仅 `+0.44 pp [−2.62, 4.00]` | `results/revision/StackCube_v2/retrain_report.md`；`results/revision/StackCube_v2/main/report.md`；`results/revision/StackCube_v2/main/pooled.csv`；`results/revision/StackCube_v2/main/paired.csv`；`docs/revision/notes/StackCube_v2_final_plan.md` §6–§7 | Supported |
| **四任务局部代价比校准（seed 101–102，0% 截断，方向性预测全成立）**：HalfCheetah `282.5 / 385.4 → α̂ = 0.40`；StackCube `13.54 / 13.06 pp → α̂ = 0.50`；Walker2d `3423.5 / 1903.8 → α̂ = 0.65`；Hopper `2323.7 / 820.5 → α̂ = 0.75`；排序 `0.40 < 0.50 < 0.65 < 0.75` 全部满足预注册预测 | `results/revision/E6/calibration/costs.csv`；`docs/revision/notes/E6_calibration_review.md`；`results/revision/StackCube_v2/e6/calibration/scene_costs.csv`；`results/revision/StackCube_v2/e6/calibration/calibration.json` | Supported |
| **四任务代价比留出检验（seed 103–105，新评测种子 `+10,000,000`）**：**HalfCheetah** `UQ(0.40) − UQ(0.90)` `+621.7 [485.0, 761.7]`，`UQ(0.40) − Post-Avg(48)` `+176.9 [27.8, 330.8]`（`− In-Order` `+608.6 [450.8, 764.8]`；主假设通过）；**Walker2d** `UQ(0.65) − Post-Avg(48)` `+351.3 [119.8, 561.0]`，`UQ(0.65) − UQ(0.90)` `−181.7 [−452.9, 79.5]`；**Hopper** `UQ(0.75) − Post-Avg(48)` `+279.4 [146.2, 411.3]`，`UQ(0.75) − UQ(0.90)` `−97.2 [−210.1, 12.7]`；**StackCube** `UQ(0.50) − Post-Avg(24)` `+3.01 pp [0.19, 5.95]`，`UQ(0.90) − Post-Avg(24)` `+4.82 pp [1.65, 7.95]`，`UQ(0.50) − UQ(0.90)` `−1.81 pp [−5.61, 2.04]`；4 任务 0 无害违规、全无时延逐位通过 | `results/revision/E6/holdout/pooled.csv`；`results/revision/E6/holdout/decision.json`；`docs/revision/notes/E6_holdout_review.md`；`results/revision/StackCube_v2/e6/holdout/pooled.csv`；`results/revision/StackCube_v2/e6/holdout/decision.json`；`docs/revision/notes/StackCube_v2_final_plan.md` §8 | Supported |
| **PickCube 饱和核验与实测推理延迟**：PickCube 无时延直连 `success_once = 100.0%`，`ood_changepoint` 变点后占用率 `In-Order 36.03%` vs `Oracle 36.33%`（近天花板）；T4 推理延迟：Walker2d `UQ` 中位 `3.1–15.8 ms`（无时延 `1.3 ms`），Hopper `full_hazard`/`in_order` 中位 `8.9–11.2 ms`，StackCube `UQ` 非重规划步中位 `2.9–9.5 ms`（远小于单次 DP 重规划 `p95 ≈ 773–808 ms`） | `results/revision/T6/absolute_pickcube.csv`；`docs/revision/notes/gemini_analysis_review.md` §1；`results/revision/T6/timing.csv`；`results/revision/E4/timing.csv`；`results/revision/StackCube_v2/main/timing.csv` | Supported |

**References**：仅引用已核实的 `paper/references.bib`（37 条，涵盖云机器人延迟、Smith 预估器失配、无时间戳网络控制与 ACK 结构、Gneiting 分位数决策论、删失估计与多重检验、时延 RL 与冻结策略补偿、基础策略/仿真器/数据集与 PAM 2025 5G 轨迹）。核实中额外纠正了早期笔记中一处作者姓氏误差：DOI `10.1002/oca.2295` 经 Crossref 核实为 **Xiao Liang and Huanshui Zhang (2017)**（姓 Liang，非 Xiao），已按 Crossref 原文记入 `liang2017linear`。

---

## 9. Open Evidence Tasks & Handoff to Stage 2

- **所有计算实验与统计检验已全部完成，无任何 `[NEEDS EVIDENCE]` 空缺项。**
- **需 Claude 审阅与作者确认的事项（进入第 2 步逐节起草前）**：
  1. 确认核心故事五句话、关键内容图及四节 Results 排序是否契合作者“围绕一个突破点、弱项收归 Limitations”的偏好；
  2. 在 §3 的 3 个备选题目中选定工作标题（建议 Option 1）；
  3. 确认 §5 的 6 张主图（由 Claude 负责绘制）和 4 张主表分工与信息密度；
  4. 确认后进入任务书第 6 节第 2 步，按 SKILL 第 1 节顺序在 `paper/manuscript.md` 中逐节起草并分节开 PR（Methods → Results → Discussion → Introduction → Related Work → Abstract & Title → 对抗自审 + `readability_report.py` 终检）。
