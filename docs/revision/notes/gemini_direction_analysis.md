# CADR 论文方向独立分析报告（Gemini，2026-12-01）

> 本报告按 `docs/revision/GEMINI_DIRECTION_BRIEF.md` 要求撰写，基于仓库已有代码、P2a 与 P2b-1 全部汇总数据、原稿 `docs/CADR.pdf` 及经核实的外部文献进行独立分析。**未改动任何代码，未运行任何新实验。**
>
> 约定：凡仓库数据或代码可直接验证的事实，均注明来源文件；尚未通过实验验证的机制推断或结果预判，均标注 **`[推测]`**。

---

## 0. 核心结论速览

1. **推荐方向（Q1）**：选择 **D 路线（以“机制分析 + 统一决策框架”为主线，融合 T10 上分位数决策并辅以零重训机制诊断，下文称 D+）**，瞄准 **Applied Intelligence（首选，CS 3 区非强制 OA）**，以 **Journal of the Franklin Institute（备选，CS 3 区非 OA）** 为控制视角备选。
   - **不推荐纯 A（直接赌 T10 胜出）**：原估计器时间常数 $\tau=48$ 过长且单靠固定 $\alpha$ 在 3 个留出 seed 上通过硬门槛的二元风险过高；即便通过，若缺少对“精度—控制背离”的机制拆解，在 2026 年密集出现的冻结策略补偿工作面前仍显单薄。
   - **不推荐 B（换场景重做不对称检验）**：既浪费宝贵的留出 seed 103–105，又极易被审稿人视为“预注册失败后更换门槛（moving the goalposts）”。长时延地板效应本身是重要科学发现，不应回避。
   - **不推荐 C（手写阈值切换规则）**：引入额外的任务相关切换阈值（如时延阈值或熵阈值）会引发“面向 Hopper 过拟合”的质疑；且数学上可证明，单一参数的上分位数规则 $k_\alpha$ 在后验集中（如长时延间隔支撑）时已自动接近 MAP，无需额外硬切换。
2. **核心机制发现（Q2）**：“后验推年龄更准，但控制表现更差”并非单一原因，而是已有 T6 / P2b-1 数据中已显现的 **三重主机制 + 两重次机制** 共同作用的结果：
   - **M1 动作平均失真（已由 T6 证据证实）**：`fixed_delay_8` 上同一风险率后验的 `ack_map_hazard`（单年龄 MAP，2649.9）与 `cadr_oracle_age` 持平，而动作加权平均 `full_hazard` 暴跌至 1750.7（差值 −899.1 [−1630.8, −282.7]）；`ood_support_shift` 上 `ack_map_hazard`（2082.4）不仅比 `full_hazard`（1495.6）高 +586.9 [+342.2, +860.2]，甚至比 `in_order_age`（约 1625.2）高出约 +457。
   - **M2 区间依赖的年龄误差代价不对称与长时延地板效应（已由 P2b-1 证实）**：中短时延下低估 1 步比高估 1 步多损失 1241–1299 分；长时延（$d \ge 8$）下双向均触底（且我们从 `offset_diagnostics.csv` 中额外发现：P2b-1 在 ±2 上通过的 `fixed_delay_8` 与 `ood_support_shift` 实际受开局上界截断 `clip(t+2, 0, t)=t` 混杂）。
   - **M3 估计器滑动窗口惯性滞后（已由 T6 证据证实）**：在 `markov_switching`（高时延段平均停留仅 10 步，而 $\tau=48$ 步）上，未做在线更新的 `fixed_prior`（2397.2）反而比在线更新的 `full_hazard`（1932.6）高出 +464.6 [+155.9, +787.7]，比 `ack_map_hazard`（1760.4）高出 +636.8。结合 `delay_belief.py` 中风险率后验可**望远镜式化简**为 $p_t(k) \propto q_t(k)\mathbf{1}[k\le K]$ 的数学性质，窗口滞后会直接转化为严重的低估偏置。
3. **PickCube 的处置（Q3）**：数据表明，即便换用连续指标 `success_occupancy` 与 `post_change_success_occupancy`，`in_order_age` 在 PickCube 上已达到 `oracle` 性能的 ~99%（`ood_changepoint` 变点后占用率 36.03% vs 36.33%，仅差 0.30 pp），**没有可测的超越空间**。建议将 PickCube 降级为“分块扩散策略机制复现与无害性验证”，用本地已有冻结权重的 **Walker2d + HalfCheetah（IQL）** 与 **StackCube / PegInsertionSide（DP）** 承担跨任务验证（构成“会摔倒的不稳定双足 vs 不会摔倒的四足 vs 准静态操作”的三类动力学对比）。

---

## 1. 文献树核实与扩展

基于 `docs/revision/REVIEW_2026-11-19.md` §2 与 `docs/revision/GEMINI_DIRECTION_BRIEF.md` §2，本文逐篇核实了全部关键新增文献的真实性与主张内容，并补充了决策论（分位数最优性）支线：

| 类别 | 文献与核实链接 | 核心内容（经核实） | 与本文的精确边界 |
|---|---|---|---|
| **经典控制：时延失配不对称** | Hocken, R. D., Salehi, S. V., & Marshall, J. E. (1983). *Time-delay mismatch and the performance of predictor control schemes*. Int. J. Control, 38(2), 433–447. [DOI:10.1080/00207178308933085](https://doi.org/10.1080/00207178308933085) | 证明 Smith 预估器中故意高估与低估时延均可改变闭环稳定性与性能，最优失配方向依赖被控对象动力学特性。 | 经典线性定常系统；本文首次在**冻结非线性离线策略 + 隐藏观测年龄**下实证分解失配不对称性与长时延地板边界。 |
| **网络控制：上界时延补偿** | Georges, J.-P., Vatanski, N., Rondeau, E., & Jämsä-Jounela, S.-L. (2006). *Use of upper bound delay estimate in stability analysis and robust control compensation in networked control systems*. [arXiv:cs/0609152](https://arxiv.org/abs/cs/0609152) | 用网络演算计算网络时延上界并输入 Smith 预估器以保证鲁棒稳定。 | 静态最坏上界补偿；本文证明 `in_order_age` 是数据驱动的逐帧最老可行上界，也是上分位数族 $\alpha=1$ 的特例。 |
| **随机时延保守 RL** | Lee, J. et al. (2025). *Reinforcement Learning via Conservative Agent for Environments with Random Delays*. [arXiv:2507.18992](https://arxiv.org/abs/2507.18992) | 将有界随机时延环境统一补齐为常数最大时延 $D_{\max}$ 等效代理，使任意常时延 RL 算法可直接使用且对时延分布变化不变。 | **需重训**常时延策略，且始终承受全局最大时延 $D_{\max}$ 代价；本文保持策略冻结，且仅在内容约束可行上界 $K_t \le D_{\max}$ 内做分位数决策。 |
| **不可观测随机时延 RL** | Wikman, J., Proutiere, A., & Broman, D. (2025/ICML 2026). *Adaptive Reinforcement Learning for Unobservable Random Delays* (ACDA). [arXiv:2506.14411](https://arxiv.org/abs/2506.14411) | 提出 interaction layer，由智能体输出未来动作矩阵应对不可观测随机动作时延与丢包，并通过模型基 ACDA 在线适应。 | **在线训练**且需修改策略输出为动作矩阵；本文针对**冻结离线策略**与原始单步/分块接口，处理**观测年龄隐藏**。 |
| **离线时延 RL** | Wu, Q. et al. (ICML 2025). *Directly Forecasting Belief for Reinforcement Learning with Delays* (DFBT). [arXiv:2505.00546](https://arxiv.org/abs/2505.00546)；Zhan, S. S. et al. (ICLR 2026). *Belief-based Offline Reinforcement Learning for Delay-Robust Policy Optimization* (DT-CORL). [OpenReview](https://openreview.net/pdf/7fce5f96b5f2d23cb6d841b1a47bc5b898768b1e.pdf) | DFBT 用非递归序列 Transformer 直接预测信念状态以降低递归误差累积；DT-CORL 联合训练信念模型与受限离线策略。 | 均假设**部署时已知精确时延**且与策略联合/重新训练；本文不改策略权重并处理隐藏年龄决策。 |
| **2026 冻结策略插拔补偿** | Mednikov, M. & Gal, O. (May 2026). *Decoupled Delay Compensation: Enhancing Pre-trained MARL Policies via Learned Dynamics Filtering*. [arXiv:2605.26286](https://arxiv.org/abs/2605.26286) | 为预训练 MARL 策略加装学习型门控动力学 + 递归卡尔曼滤波层，不重训策略，应对随机时延与丢包。 | 假设异步观测到达时可由滤波层确定时序对齐；未研究隐藏观测年龄、风险率后验与年龄决策失真。 |
| **2026 冻结 RL + Smith 预估** | Wafi, M. K. (Nov 2026). *Deep Reinforcement Learning with Smith-Predictor Delay Compensation*. [arXiv:2611.00668](https://arxiv.org/abs/2611.00668) | 在无时延环境训练 DDPG，部署时外挂常时延 Smith 预估器，并给出线性/Lipschitz 鲁棒稳定性分析。 | 面向一阶植物与**常数输入时延**；本文面向高维连续控制、非平稳隐藏观测年龄与分布推断—控制背离。 |
| **2026 冻结 DP / VLA 异步补偿** | Black, K., Galliker, M. Y., & Levine, S. (NeurIPS 2025). *Real-Time Chunking* ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)); Guo, T. & Guo, M. (Jun 2026). *Action ControlNet* ([arXiv:2606.25985](https://arxiv.org/abs/2606.25985)); Wang, T. et al. (Aug 2026). *RAPAC-DP* ([arXiv:2608.15924](https://arxiv.org/abs/2608.15924)) | 针对云端/推理时延导致的动作块衔接抖动，通过冻结已提交动作前缀的 inpainting 或轻量 LoRA/ControlNet 残差适配器实现异步平滑执行。 | 均针对**已知推理/执行时延**的动作块衔接；本文解决**未知非平稳观测年龄**，且证明动作平均/窗口滞后同样损害分块 DP 的变点后表现。 |
| **网络控制：无时间戳与 ACK 结构** | Schenato, L. et al. (2007). *Foundations of Control and Estimation Over Lossy Networks*. Proc. IEEE, 95(1), 163–187. [DOI:10.1109/JPROC.2006.887306](https://doi.org/10.1109/JPROC.2006.887306)；Xiao, L. & Zhang, H. (2016 CCC / 2017 OCAM). *Linear optimal filter for system subject to random delay and packet dropout*（无时间戳随机时延与丢包线性最优估计，[DOI:10.1002/oca.2295](https://doi.org/10.1002/oca.2295)；*注：核实中发现第一版文献树所记“Yang–Fu–Zhang IJRNC 2014”实为该组关联文献混淆，无时间戳线性最优滤波的准确出处为 Xiao & Zhang*）。 | Schenato 建立 TCP-like（带 ACK）与 UDP-like 估计控制分离定理；Xiao & Zhang 在无时间戳随机时延与丢包下构造线性最优卡尔曼滤波。 | 均限于线性高斯系统与二次型代价（对称损失下条件均值最优）；本文展示在**非线性冻结策略**下，条件均值/动作平均不再最优，从而需要风险厌恶决策。 |
| **决策论：非对称损失与分位数** | Gneiting, T. (2011). *Making and Evaluating Point Forecasts*. JASA, 106(494), 746–762. [DOI:10.1198/jasa.2011.r10138](https://doi.org/10.1198/jasa.2011.r10138) / [arXiv:0912.0902](https://arxiv.org/abs/0912.0902) | 严格证明在广义分段线性非对称损失（如 $L_\alpha(k,\hat{k}) = c_{\text{under}}(k-\hat{k})_+ + c_{\text{over}}(\hat{k}-k)_+$）下，贝叶斯最优单点决策恰为后验 $\alpha$-分位数，$\alpha = c_{\text{under}}/(c_{\text{under}}+c_{\text{over}})$。 | 为本文 T10 上分位数年龄决策提供严谨的统计决策论基础，替代“直觉启发式”。 |

**文献格局判断**：2025–2026 年“冻结策略 + 即插即用动力学/适配层补偿”赛道已非常拥挤（DDC、Smith-RL、RTC、ACNet、RAPAC-DP）。继续讲“我们提出了一个不重训的即插即用框架”或“删失 ACK 很有用”必然撞车且站不住脚。**真正空白且有辨识度的切入点是**：在“无时间戳 + 延迟 ACK”的隐藏年龄设定下，**揭示并解决“贝叶斯年龄推断准确 ≠ 冻结策略闭环控制最优”的决策论悖论**。

---

## Q1：方向选择与方案对比

### 1.1 先看现有数据给出的硬约束

综合 `results/revision/T6/paired_hopper.csv`、`results/revision/T6/absolute_hopper.csv`、`results/revision/T6/decision.json` 与 `results/revision/P2b1/`，在 Hopper 上存在三个不容回避的硬事实：

1. **原方法（含修正后的风险率后验）在控制回报上明确输给零统计基线 `in_order_age`**（5 seed，原始回报）：
   - `markov_switching`：`full_hazard` 1879.9 vs `in_order_age` 2865.4（差值 **−985.5 [−1270.3, −686.2]**）；
   - `ood_changepoint`：2196.4 vs 2609.1（差值 **−412.7 [−663.7, −177.5]**）；
   - `iid_in_support`：2911.6 vs 3286.8（差值 **−375.2 [−589.2, −172.7]**）；
   - `fixed_delay_4`：2967.1 vs 3225.3（差值 **−258.2 [−537.6, −12.8]**）；
   - `fixed_delay_8`：1690.3 vs 2636.9（差值 **−946.6 [−1469.6, −390.8]**）。
2. **`in_order_age` 远未达到 `oracle` 上界，统计信息仍有巨大理论提分空间**（5 seed，原始回报，`results/revision/T6/absolute_hopper.csv`）：
   - `markov_switching`：`in_order_age` 2865.4 vs `oracle` 3411.3（空间 **+545.9**）；
   - `drifting_to_long_delay`：2805.2 vs 3444.5（空间 **+639.2**）；
   - `ood_support_shift`：1543.0 vs 2315.6（空间 **+772.6**）；
   - `ood_changepoint`：2609.1 vs 3517.1（空间 **+908.0**）。
   - 更关键的是，在 seed 101/102 的 `ood_support_shift` 上，**单年龄风险率 MAP（`ack_map_hazard`）已拿到 2082.4**，高出 `full_hazard`（1495.6）**+586.9 [+342.2, +860.2]**，且高出同 seed 的 `in_order_age`（约 1625.2）约 **+457**（seed 101: +832，seed 102: +82，`results/revision/T6/paired_hopper.csv` 第 271、274–275 行）！这直接证明：**统计推断并不是无用的，而是 `full_hazard` 的“动作平均 + 窗口惯性”把推断带来的收益全吃掉了**。
3. **“删失信息”在当前 1000 步 Hopper 评测中没有可辨的控制收益**（所有长时延场景 `full_hazard − no_censoring` 区间均跨零：`drifting` +59.1 [−83.6, +189.2]、`ood_support_shift` +2.5 [−123.6, +109.9]、`ood_changepoint` +16.5 [−116.4, +134.6]），仅在短回合（100 步）PickCube 的 `fixed_delay_8` 与 `ood_changepoint` 占用率上有 +1.3–1.5 pp 的小幅正信号（`results/revision/T6/paired_pickcube.csv` 第 135、219、228 行）。

### 1.2 四个候选方案（及推荐的加强版 D+）逐项对比

| 维度 | 选项 A：直接跑 T10 留出检验 | 选项 B：换场景重做 P2b-1，再跑 T10 | 选项 C：按时延/熵切换决策规则 | 选项 D（纯分析 + 简单规则） | **推荐：选项 D+（机制诊断 + 统一上分位数/快遗忘框架）** |
|---|---|---|---|---|---|
| **核心贡献一句话** | 提出基于风险率后验的上分位数年龄决策，证明其在未知时延下胜过“按顺序到达”。 | 在无地板效应场景补证年龄误差不对称，再推出上分位数决策。 | 设计随延迟长度/后验熵在“偏陈旧”与“高命中 MAP”间切换的自适应规则。 | 系统揭示冻结策略在隐藏年龄下的四条经验规律，并给出简单有效决策基线。 | **揭示冻结离线策略下“精准贝叶斯年龄推断反伤闭环控制”的三重机制（动作混合失真、区间依赖误差不对称、窗口惯性），提出统一的单年龄上分位数决策族（含 `in_order_age` 为 $\alpha=1$ 特例），并界定统计推断何时超越零统计基线。** |
| **与文献树的区别** | 与 Hocken 1983 / Georges 2006 的工程先例较近，新意仅在“上分位数”一处，偏薄。 | 同 A，且重做实验容易削弱方法论可信度。 | 相比 Lee 2025（全局常数上界）多了在线自适应，但切换机制近似启发式工程调参。 | 与所有 2026 年“即插即用补偿”论文形成强错位竞争：别人宣称补偿有效，我们拆解隐藏年龄下决策为何失效。 | **兼具 D 的强差异化与 A 的方法闭环**：(1) 修正并化简条件风险率后验；(2) 用 Gneiting 2011 决策论统一 MAP、中位数与 `in_order_age`；(3) 量化对比不稳定双足/非终止四足/分块操作三类动力学。 |
| **审稿人最可能的质疑** | ① P2b-1 已失败，上分位数的实证前提不稳；② 为何固定 $\tau=48$ 在 Markov/变点下表现差，是不是拿 $\alpha$ 硬补 $\tau$ 的锅？③ 仅多了一个超参 $\alpha$，创新量不足。 | ① **致命质疑**：预注册失败后更换场景并消耗留出 seed，存在事后挑场景/数据窥探；② 长时延触底问题被藏起来了。 | ① 阈值（何时切换 + $\alpha$）如何跨任务设定？Hopper 在 $d=8$ 触底，Walker2d/PickCube 不一样；② 过度工程化、缺乏理论依据。 | ① 如果只给一个“按顺序到达就够了”的负结论，审稿人可能觉得“缺正面方法贡献”（部分三区期刊偏好“分析+建设性改进”）。 | ① 仍需回应“为何观测包无序号却有 $\ell=1$ ACK”的设定合理性；② 若 T10 在 3 留出 seed 上仅部分场景胜过 `in_order_age`，需如实界定适用边界（但**不会导致整篇拒稿**）。 |
| **还需实验与 T4 时长** | Hopper T10 选参+留出（~2.5 h）+ 跨任务 Walker2d/HalfCheetah/ManiSkill + trace（~10–14 h）。 | 重跑 P2b-1（~1.5 h）+ 同 A（~12–16 h）。 | 需新写代码、单测、网格调两个超参 + 留出 + 跨任务（~15–22 h）。 | 机制诊断 + 跨任务核心对比（~6–10 h）。 | 必须做约 **7–9 GPU 小时**（含零代码改动机制诊断 + T10 选参与留出 + Walker2d/HalfCheetah 跨任务）；有更好扩展约 +6–8 GPU 小时（StackCube + 实测 trace）。 |
| **失败风险** | **高**。见 §1.3 分析：$\tau=48$ 惯性可能拖累 T10 在 Markov/OOD 变点上难以显著胜过 `in_order_age`，且 3 seed 区间偏宽，一旦未达“≥2/4 严格为正”全盘卡死。 | **高**。既有 A 的全部风险，又叠加“学术规范/事后改标”的审稿雷区。 | **中高**。跨任务阈值泛化极易失效，代码迭代和审稿成本高。 | **低**，但上限略低（可能被归为偏工程的经验性报告，较难冲进 JFI 或高口碑 3 区）。 | **极低（抗脆弱结构）**：无论 T10 留出结果是“全面胜出”还是“在宽支撑/漂移场景胜出、快切换场景持平”，整篇论文的科学发现与方法闭环都完整成立。 |

### 1.3 为什么单靠选项 A 有隐患、而选项 C 其实是多余的？

1. **选项 A 的隐藏风险（`[推测]`，基于 `delay_belief.py` 代码数学推导）**：
   - 在 `markov_switching` 中，低时延段 `{0,1,2}` 占稳态 71.4%（平均驻留 25 步），高时延段 `{3,5,7}` 占 28.6%（平均驻留 10 步，`configs/generated_formal_v1_hopper_cadr_seed101.json` 第 80–117 行）。当 $\tau=48$ 时，稳态估计分布 $q_t$ 在 `{0,1,2}` 上总质量高达 ~70%；
   - 当进入高时延段且 $K=5$ 时，条件后验 $p_t(k) \propto q_t(k)\mathbf{1}[k\le 5]$ 在 `{0,1,2}` 上的累积概率约为 $0.70/(0.70+0.20) \approx 0.78$！这意味着 $\alpha=0.50$ 和 $\alpha=0.75$ 仍然会选出 $k=1$ 或 $2$（严重低估！），只有 $\alpha \ge 0.90$ 才能跨过 `{0,1,2}` 选到 $3$ 或 $5$；
   - 而在 `ood_changepoint`（$t=250$ 突变至 `{5,8,11}`），受 $\tau=48$ 的历史权重拖累，突变后前 15–25 步内 $\sum_{k\le 2} q_t(k)$ 仍可能高于 0.90，导致 Hopper 在关键过渡期摔倒。因此**如果不先通过诊断把 $\tau$ 滞后拆清楚，纯跑 T10（选项 A）很可能得到一个含糊不清的负结果或边界结果**。
2. **为什么无需选项 C 的手写切换阈值（数学推导）**：
   - 在 `ood_support_shift`（支撑 `{8,12,16}`，概率 `[0.20, 0.45, 0.35]`）下，考察单参数 `upper_quantile`（以 $\alpha=0.85$ 为例）：
     - 若可行上界 $K \in \{8,9,10,11\}$，真实分布只在 $8$ 有质量，$p_t(8) > 0.95$，因此 $k_{0.85} = 8$（**与 MAP 完全一致**，而 `in_order_age` 会盲选 $9/10/11$ 导致掉分）；
     - 若 $K \in \{12,13,14,15\}$，$p_t(8) \approx 0.31, p_t(12) \approx 0.69$，累积概率在 $k=12$ 达到 $1.0 \ge 0.85$，因此 $k_{0.85} = 12$（**再次与 MAP 一致**，精准避开空白间隔 $13/14/15$！）；
     - 仅当 $K \ge 16$ 时，MAP 选 12 而 $k_{0.85}$ 选 16。
   - 可见，**单参数上分位数规则本身在离散/间隔长时延下就自然退化为高命中率点估计，在短中时延多峰不确定时自动偏向陈旧**，无需选项 C 的人为硬切换！
3. **目标期刊适配度**：
   - **Applied Intelligence（首选，中科院 3 区，混合非强制 OA）**：高度契合“实用 AI 问题 + 反直觉现象的严谨消融诊断 + 简单可解释且零重训的统一算法 + 实测网络回放与推理延迟报告”。D+ 路线讲清楚“为什么贝叶斯平均在隐藏年龄下失效 + 单参数分位数如何统一解决”，逻辑非常紧实。
   - **Journal of the Franklin Institute（备选，中科院 3 区，订阅制）**：更看重控制理论语言与定理/命题。若改投 JFI，可在 D+ 基础上强化：(a) 风险率后验精确性与望远镜化简命题；(b) 与 Smith 预估器失配理论（Hocken 1983, Georges 2006）及非对称决策论（Gneiting 2011）的形式化衔接；(c) 将 `ack_lag > 1` 或小概率 ACK 丢失的敏感性作为补充鲁棒性实验。

---

## Q2：机制解释与零重训诊断方案

“风险率后验 MAP 命中率远高于 `in_order_age`（如 IID 87% vs 68%、Markov 75% vs 63%、OOD 变点 72% vs 48%，见 `docs/revision/notes/P2a_decision.md` §2），但控制回报反过来大幅落后”，这是整篇论文最具学术含金量的现象。结合代码（`controllers.py`、`delay_belief.py`）与 T6 / P2b-1 数据，我们将原因拆解为 **5 种可分离机制**，其中 **M1–M3 已有直接数据支撑**，且全部 5 种均可**零重训、极低成本**完成精确诊断。

### 机制总表

| 编号 | 机制名称 | 现有证据强度 | 对“推得准却控得差”的解释力 | 零重训诊断是否需改代码 | T4 预计时长 |
|---|---|---|---|---|---|
| **M1** | **跨年龄动作混合失真**（含先验尾泄漏） | **强（T6 已直接证实）** | 解释 `fixed_delay_4/8`（−899）与 `ood_support_shift`（−587）的大部分损失 | **否**（直接用现有 `ack_map_hazard` / `state_mean` / `upper_quantile`） | ~0–27 min |
| **M2** | **区间依赖的年龄误差代价不对称与长时延地板** | **强（P2b-1 已证实中短时延与地板）** | 解释 `iid`、`markov` 中“只高估的 `in_order_age` 胜过双向出错的 MAP” | **否**（直接用现有 `cadr_oracle_age_offset` 换场景） | ~15–20 min |
| **M3** | **估计器窗口惯性与先验偏置**（$\tau=48$ 过慢） | **强（T6 `fixed_prior > full_hazard` 已证实）** | 解释 `markov`（−985）、`ood_changepoint`（−413）及 PickCube 变点后占用率（−8.83 pp） | **否**（CPU 仿真 10 s + 现有配置改 `posterior_decay_time` / `prior_strength`） | CPU 10 s + GPU ~18 min |
| **M4** | **多步 rollout 模型累积误差** | **强（T6 `clean_direct − oracle` 已证实）** | 解释为何 $d \ge 8$ 进入精度悬崖与地板效应，以及 `fixed_delay_16` 上 `oracle` 反而低于 `full_hazard` | **否**（`evaluate_dynamics_checkpoint.py` + 已有 T6 表） | ~2 min |
| **M5** | **步间动作抖动与“精确步/不确定步”交替切换** | **中（`[推测]`，待量化）** | 可能加剧不稳定双足系统的姿态扰动，在 `iid`/`markov` 额外扣分 | 极小（仅读现有 `diagnostics()` 或加 5 行动作 TV 统计，不改控制逻辑） | ~5–10 min |

---

### 逐机制深度剖析与诊断设计

#### M1：跨年龄动作混合失真与先验尾泄漏（Action-Blending Distortion）

- **机制说明**：
  1. 在 `delay_belief.py`（第 18–74 行）中，由于生存因子望远镜相消，观测变化步的风险率后验精确化简为：
     $$p_t(k) = \frac{q_t(k)}{\sum_{u=0}^{K} q_t(u)}, \quad k \in \{0, \dots, K\}.$$
  2. 在 `CensoredAckDelayEstimator`（`delay_belief.py` 第 205–206、262 行）中，弱指数先验 $q_0(d) \propto \exp(-d / \max(1, D_{\max}/3))$ 以 `prior_strength=2.0` 始终混在计数里。在 `fixed_delay_8` 的稳态下（有效样本总权重 $\approx 45$），先验仍在 $k \in \{0,\dots,7\}$ 上残留约 2–3% 质量（开局前 25 步超过 20%）。
  3. 当采用 Eq. (13) 的动作平均（`aggregation=action_mean`）时，控制器在**步态相位截然不同的候选年龄状态**上分别求非线性策略 $\pi_\phi(\hat{s}_t^{k,m})$ 再做线性平均。由于连续控制（尤其是跳跃/双足步态）的最优动作集合非凸，“落地缓冲”与“蹬地起跳”动作的加权平均往往是一个让 Hopper 直接失稳摔倒的无效力矩。
  4. **已有强证据**（`results/revision/T6/paired_hopper.csv`，seed 101/102）：
     - `fixed_delay_8`：同一后验下，**单年龄 `ack_map_hazard` = 2649.9（与 `oracle` 逐位持平）**，而 `full_hazard` 仅 **1750.7**（差值 **−899.1 [−1630.8, −282.7]**）；甚至只改聚合顺序的 `full_hazard_state_mean` 也达到 **2556.0**（高出 `action_mean` **+805.3 [+287.5, +1441.6]**）。
     - `ood_support_shift`（`{8,12,16}`，候选年龄间距高达 4 步）：`full_hazard` = 1495.6，而 **`ack_map_hazard` = 2082.4**（差值 **+586.9 [+342.2, +860.2]**，且反超同 seed `in_order_age` 约 +457！）。
- **零重训诊断**：
  - **诊断 D-M1**：在 Hopper 留出 seed 103–105 上补跑 `ack_map_hazard`（仅 3 seed × 9 min ≈ **27 min**），并与 `full_hazard`、`in_order_age`、`upper_quantile` 配对对比。预期检验：`ack_map_hazard − full_hazard` 在 `fixed_delay_4`、`fixed_delay_8`、`ood_support_shift` 持续显著为正，彻底坐实“单年龄决策优于动作平均”。

#### M2：区间依赖的年龄误差代价不对称、地板效应与 P2b-1 开局截断混杂

- **机制说明**：
  1. 在中短时延下，低估年龄（预测步数不足）使输入偏向陈旧状态（退化向 `direct`，而 `direct` 在 `fixed_delay_4` 仅得 4.3 分、在 `markov` 仅得 266.4 分），引发滞后过冲与失稳摔倒；高估 1 步虽引入 1 步额外动力学预测误差，但在短中预测步长内动力学模型仍较准确（`clean_direct − oracle` 在 `fixed_delay_4` 上仅 +257，区间跨零），因此代价小得多。这与经典 Smith 预估器文献中“低估死区时间比高估更易诱发相位裕度崩塌与振荡”的机理呼应（Hocken et al., 1983）。
  2. 在长时延（$d \ge 8$）下，动力学 rollout 本身已临近失稳边界（`oracle` 从 3483 降至 `fixed_delay_8` 的 2637、`ood_support_shift` 的 2316），此时任何方向偏离 1 步都会使误差越过稳定域，导致双向触底（P2b-1 中 `fixed_delay_8`：0 偏移 2650，−1 跌至 759，+1 跌至 624）。
  3. **对 P2b-1 数据的补充新发现（来自 `results/revision/P2b1/offset_diagnostics.csv` 第 6–9、14–17 行）**：
     - P2b-1 在 `±2` 偏移上虽然名义上通过了 3/4 场景（包含 `fixed_delay_8` 的 −58.8 与 `ood_support_shift` 的 −86.6），但查看步数诊断可知：`offset = -2` 的总决策步数仅 **360 步**（40 回合 = 每回合仅存活 9 步，得分 6.58），而 `offset = +2` 的 `fully_clipped_steps` 恰为 **360 步（21.6%）**（`ood_support_shift` 为 460 步 / 21.5%）。
     - 原因是开局前 $d$ 步（首包未达前）真实年龄为 $t$，此时正偏移被 `clip(t+2, 0, min(t, max_delay)) = t` **截断回零误差的精确年龄**，而负偏移 `max(0, t-2)` 从第 2 步起就严重错误，导致开局瞬间摔倒！这说明 **P2b-1 在长时延下不仅存在稳态地板效应，在 ±2 上还存在开局上界截断偏置**。这一细节应在论文中诚实披露，反而会极大提升方法论严谨度。
- **零重训诊断**：
  - **诊断 D-M2**：在不触碰留出 seed 103–105 的前提下，仅在 **Hopper seed 101–102** 上用现有 `cadr_oracle_age_offset`（零代码改动）补测 `fixed_delay_2` 与 `drifting_to_long_delay`（2 seed × 2 场景 × 4 偏移 × 20 回合 ≈ **15–20 min**），与已有 P2b-1 结果合并绘出**“基准时延 × 偏移方向”的二维代价曲面图**（清晰呈现 $d \in \{1..4\}$ 强不对称区 vs $d \ge 8$ 双向坍塌地板区）。（若希望排除开局截断，可在附录补充说明或记录 $t \ge d$ 后的稳态存活率，无需重跑即可说明开局步数分布。）

#### M3：估计器窗口惯性滞后（非平稳切换下导致系统性低估）

- **机制说明**：
  1. 现有估计器参数 `memory_steps=128, decay_time=48.0`（`configs/generated_formal_v1_hopper_cadr_seed101.json` 第 23–24 行）在快速切换和突变场景中严重滞后：
     - `markov_switching` 中高时延段 `{3,5,7}` 平均仅持续 **10 步**（$p_{11}=0.90$），而 $\tau=48$ 是其停留时间的 **4.8 倍**，导致 $q_t$ 几乎不跟踪状态切换，长期停留在约 71% 质量集中于 `{0,1,2}` 的稳态混合分布上。因此一旦切到高时延段，MAP 几乎必然输出 0–1 步，引发灾难性低估。
     - **已有铁证**（`results/revision/T6/paired_hopper.csv` 第 198–201 行，seed 101/102）：在 `markov_switching` 上，**完全不做在线更新的弱指数先验 `fixed_prior`（2397.2）竟然显著击败在线更新的 `full_hazard`（1932.6，差值 −464.6 [−787.7, −155.9]）与 `ack_map_hazard`（1760.4）**！原因正是 `fixed_prior` 分布平缓，给 `{3,5,7}` 留了更大权重，低估程度反而轻于被 Regime 0 历史锁死的在线估计器！
     - 同理，在 `ood_changepoint`（Hopper：$t=250$ 突变，$\tau=48$；PickCube：$t=25$ 突变，$\tau=24$）上，突变后数十步内历史权重持续把 $p_t$ 拉回短时延区间，直接造成 Hopper 变点后早期摔倒（`full_hazard` 2196 vs `in_order_age` 2609 vs `oracle` 3517）以及 PickCube 变点后成功占用率暴跌（`full_hazard` 27.20% vs `in_order_age` 36.03% vs `oracle` 36.33%，`paired_pickcube.csv` 第 227 行）。
  2. 这也同时解释了 **为什么“删失信息”在 Hopper 上几乎无用**：在 `decay_time=48` 且总长 1000 步的设定下，突变后仅前 ~5–11 步存在未到达的右删失包，其总权重远小于窗口内累积的几十个旧完整 ACK 权重（总权重 ~45），对 $q_t$ 的拉动转瞬即逝；而在总长仅 100 步、$\tau=24$ 的 PickCube 上，那几个删失步占回合比例高得多，才在 `ood_changepoint` 和 `fixed_delay_8` 的 `success_occupancy` 上显出 +1.1–1.5 pp 的微弱正效应。
- **零重训诊断（完全无需改代码！）**：
  - **诊断 D-M3a（纯 CPU 推断仿真，约 10 秒）**：用 `scripts/revision/age_error_direction.py` 的相同信道仿真逻辑，扫描 `decay_time` $\tau \in \{8, 12, 24, 48\}$ 与 `prior_strength` $\in \{0.2, 2.0\}$，分别统计 **`markov_switching` 的高时延段（Regime 1）内部**、**`ood_changepoint` 突变后窗口 $t \in [250, 310]$** 的低估率、平均有符号偏差及 `fixed_delay_8` 上的先验泄漏质量。
  - **诊断 D-M3b（Hopper seed 101–102，约 18 min GPU）**：直接修改配置中已有的 `posterior_decay_time`（例如对比 $\tau=12$ vs 默认 $\tau=48$）和 `posterior_prior_strength`（例如 $0.2$ vs $2.0$），在 4 个重点场景 + `fixed_delay_8` 上跑 `ack_map_hazard` 与 `full_hazard`（不触碰留出 seed 103–105）。`[推测]`：减小 $\tau$ 将显著缓解 `ood_changepoint` 与 `markov_switching` 的滞后，但会增大平稳随机场景（`iid`、`ood_support_shift`）的估计方差——从而清晰展现**“快遗忘 vs 估计方差”的固有权衡**，进一步凸显上分位数决策（对小幅低估偏置天然免疫）的价值！

#### M4：多步动力学 rollout 的模型累积误差

- **机制说明**：
  - `results/revision/T6/paired_hopper.csv`（5 seed）中的 `clean_direct − cadr_oracle_age` 已直接度量纯动力学模型误差：
    - $d=1$: −50.1；$d=2$: −53.9；$d=4$: +257.4（区间均跨零，模型误差可忽略）；
    - $d=8$: **+845.9 [+81.1, +1643.9]**；
    - `ood_support_shift`（均值 12.6 步）: **+1167.1 [+565.6, +1789.2]**；
    - $d=16$: **+2084.2 [+1677.7, +2449.4]**。
  - 同时，集成规模消融（`single_model` vs 5 成员 `full_hazard`，seed 101/102）显示：短时延下两者相当甚至单模型略高（`iid` 3228 vs 3039），但到长时延 $d=8/16$ 与 `ood_support_shift` 时 5 成员集成反超 +196 至 +907 分。说明模型集成的价值在于抑制长步长 rollout 的方差发散。
- **零重训诊断**：
  - **诊断 D-M4（约 2 min GPU）**：在冻结 Hopper 动力学权重上直接运行已有 `evaluate_dynamics_checkpoint.py`（或在 clean 轨迹上评估 1–16 步开环预测 MSE），画出“预测步长 $k$ vs 归一化状态误差 MSE”曲线，并与 `clean_direct − oracle` 曲线并列展示，直观说明为何 $d \approx 8$ 是 Hopper 的失稳拐点。

#### M5：步间动作抖动与“精确步/不确定步”交替切换（`[推测]`）

- **机制说明**：
  - 如 `docs/revision/REVIEW_2026-11-19.md` §1.1 所示，在 $\ell=1$ 与内容约束下，约 26%–61% 的决策步为“观测未变（年龄精确点质量）”，其余为“观测变化（年龄存在后验不确定性）”。
  - 对于 `full_hazard`，控制器在相邻控制步间不断切换于“单一点质量锐利动作”与“多年龄平滑平均动作”之间；对于 `ack_map_hazard`，相邻变化步之间的 MAP 年龄估计可能发生跳变。`[推测]` 这种步间动作高频抖动会在临界稳定的双足步态中诱发跌倒。
- **零重训诊断**：
  - **诊断 D-M5（约 5–10 min GPU，或若保留现有逐回合诊断 JSON 则 0 min）**：直接提取 `CadrController.diagnostics()` 中已记录的 `mean_action_disagreement`、`mean_age_hypothesis_state_disagreement` 与 `mean_conditioned_age_entropy`（`controllers.py` 第 241–250 行），并在一次轻量诊断运行中统计逐回合动作总变差 $\text{TV}(a) = \frac{1}{T-1}\sum_t \|a_t - a_{t-1}\|_2$（特别是观测变化步前后的动作跳变幅值），对比 `full_hazard`、`ack_map_hazard`、`upper_quantile`、`in_order_age` 与 `oracle`。

---

## Q3：推荐方向的论文叙事

### 3.1 标题草案（按目标期刊风格给两版）

- **首选版（面向 *Applied Intelligence*）**：
  > *When Accurate Delay Inference Hurts Control: Staleness-Averse Age Decision for Frozen Offline Policies under Hidden Non-Stationary Observation Delays*
  （中文意译：当精准的时延推断反伤控制：隐藏非平稳观测时延下冻结离线策略的偏陈旧年龄决策）
- **稳健控制版（面向 *Journal of the Franklin Institute*）**：
  > *Asymmetric Age-Error Costs and Upper-Quantile State Reconstruction for Frozen Offline Policies under Hidden Non-Stationary Observation Delays*
  （中文意译：隐藏非平稳观测时延下冻结离线策略的非对称年龄误差代价与上分位数状态重建）

### 3.2 一句话核心贡献

> 针对“冻结离线策略 + 无时间戳隐藏观测年龄 + 延迟 ACK”部署设定，本文修正了条件观测年龄的离散风险率后验并首次系统揭示“年龄推断更准却导致闭环控制更差”的三重机制（动作平均失真、区间依赖非对称误差代价、窗口滞后），进而提出基于非对称损失决策论的单年龄上分位数重建框架——将 MAP、中位数与零统计“按顺序到达”强基线统一为单参数族（$\alpha=1$ 精确退化），在不重训任何策略与动力学参数的前提下实现跨连续控制与操作任务的稳健时延补偿。

### 3.3 引言逻辑链（5 步闭环）

1. **问题（Problem）**：云端/边缘机器人与网络化控制系统常需直接复用从干净离线数据训练好的冻结策略（IQL、Diffusion Policy 等），但在非平稳通信时延、时钟不同步或中继重打时间戳的 keep-last 中间件接口下，控制器读到的是历史状态值 $\tilde{s}_t$ 而不知其精确观测年龄 $K_t$，仅有滞后的传输层确认（ACK）反馈。
2. **缺口（Gap）**：
   - 现有冻结策略时延补偿方法（DDC、Smith-RL、RTC、RAPAC-DP、Action ControlNet）大多假设观测或执行时延已知；
   - 涉及时延/年龄推断的工作普遍隐含“**更准的后验分布 + 后验动作/状态平均 = 更好的控制表现**”这一线性二次高斯（LQG）直觉（源自 Schenato 2007、Yang–Fu–Zhang 2013 等线性分离原理），却从未在非线性冻结策略上检验其是否成立，也忽视了零统计的“按顺序到达（`in_order_age`）”这一天然上界基线。
3. **发现（Discovery — 本文最亮眼的转折）**：
   - 首先，我们在 $\ell=1$ 延迟 ACK 与内容约束下推导出精确的条件离散风险率后验，并证明其因生存函数相消而化简为截断分布 $p_t(k) \propto q_t(k)\mathbf{1}[k\le K_t]$，修复了直接截断无条件 CDF 乘积（原 Eq. 9/10）的理论偏差（TV 误差从 0.33–0.66 降至 ~0）。
   - 然而，令人意外的是：尽管修正后的后验在年龄命中率上大幅领先 `in_order_age`（71–87% vs 42–68%），将其接入标准动作平均控制器后，闭环回报反而在关键非平稳与固定时延场景大幅输给 `in_order_age`（−258 至 −986 分），且右删失信息在长回合控制中并未产生显著增益。
   - 通过受控消融与特权年龄偏移诊断，我们定位了该“推断—控制背离”的三重原因：(i) 跨年龄非线性动作平均失真（含先验尾泄漏）；(ii) 中短时延下“低估年龄远比高估有害”的非对称代价，以及长时延（$d \ge 8$）下受模型累积误差支配的双向坍塌地板；(iii) 估计器滑动窗口在快切换/突变时的滞后惯性。
4. **方法（Method）**：
   - 受经典 Smith 预估器失配分析（Hocken et al., 1983）与非对称分段线性损失最优决策论（Gneiting, 2011）启发，将“多年龄动作平均”替换为**单年龄上分位数决策**：$k_\alpha = \min\{k : \sum_{j \le k} p_t(j) \ge \alpha\}$，沿已执行动作做单步长因果 rollout（IQL 聚合成员动作，DP 聚合重构状态并保持原动作块执行机制）。
   - 该规则同时达成三个目标：(a) 彻底消除跨年龄动作平均失真与先验尾泄漏；(b) 通过单一可解释参数 $\alpha \in (0,1]$ 统一中位数、风险厌恶决策与 `in_order_age`（命题证明 $\alpha=1$ 逐位等价）；(c) 在无时延下保持与原策略逐位一致（写为构造命题而非实验卖点）。
5. **证据（Evidence）**：
   - 在多类动力学任务上以冻结权重、严格配对和层次 bootstrap 验证：不稳定终止双足控制（Hopper、Walker2d）、非终止连续运动（HalfCheetah）与分块扩散操作（PickCube + StackCube / PegInsertionSide），叠加 5 条实测 5G/WiFi 网络 trace 回放与同步 CUDA 步耗报告。

### 3.4 如何诚实、专业地处理已失败的部分

| 已失败/不利结果 | 论文中的诚实处理方式（绝不粉饰、反而化为加分项） |
|---|---|
| **原核心卖点“删失 ACK（Censored ACK）”未通过检验** | ① **标题与摘要彻底移除“Censored”卖点**；② 在方法节保留删失 EM 估计器作为标准完整实现（与 `no_censoring` 一并保留在消融表）；③ 在实验节**明确报告负结果**：在长回合 MuJoCo 场景中 `full_hazard − no_censoring` 区间全跨零（解释原因：$\ell=1$ 下删失仅影响变点/开局极少数步，被指数窗口历史稀释），而在 100 步短回合 PickCube 的变点后成功占用率上有 +1.47 pp 微弱正效应。审稿人会非常欣赏这种诚实的消融归因。 |
| **P2b-1 预注册判定未通过（−1 vs +1 仅 2/4，−2 vs +2 为 3/4）** | ① **直接按“机制边界发现”如实报告全部 5 个场景的偏移曲线（含失败的 `fixed_delay_8` 与 `ood_support_shift`）**，绝不隐藏或宣称“全局不对称”；② 清晰呈现区间分化：中短时延（`fixed_delay_4`、`markov`、`iid`）存在显著负向不对称（差值 −1241 至 −1299），长时延（$d \ge 8$）进入双向触底的精度悬崖区；③ 主动指出 `±2` 在长时延下存在开局上界截断混杂（`fully_clipped_fraction` 约 21.5%），并补以 `fixed_delay_2` / `drifting` 的完整代价曲面。这样“不通过的预注册检验”反而成了揭示**双区间（中短时延不对称区 + 长时延地板区）物理边界**的关键证据！ |
| **`in_order_age` 非常强（甚至在部分场景逼近最优）** | ① 将 `in_order_age` 放入**所有主表**，并从理论上解释其为什么强（零延迟滞后、零低估误差、固定时延下与 oracle 完全一致）；② 将其纳入上分位数框架作为 $\alpha=1$ 特例，把“零统计启发式”与“统计贝叶斯决策”从对立关系变为连续谱；③ 明确给出工程选型建议：在极快切换或近似固定时延下 $\alpha \to 1$（`in_order_age`）即接近最优；在宽间隔支撑、缓漂移或中高长时延不确定场景下，统计上分位数（$\alpha < 1$）能显著回收 `in_order_age` 的过估损失。 |
| **$\ell=1$ 无丢包 ACK 假设的脆弱性** | 在 Problem Formulation 中明确界定适用的工程边界（应用层读取 keep-last 中间件缓冲 + 底层传输层 1 步确认），在 Limitations 中坦诚说明随机回传滞后 $\ell_g$ 与 ACK 丢包需推广为递推贝叶斯滤波（作为未来工作，或按目标期刊需要补一个轻量敏感性检查）。 |

### 3.5 PickCube 的去留与替代方案

1. **为什么 PickCube 不能继续做主分辨任务**（基于 `results/revision/T6/absolute_pickcube.csv` 与 `paired_pickcube.csv`）：
   - `success_once` 与 `success_at_end` 在所有非 `full_legacy` 核心方法上几乎全部饱和在 97.5%–100%；
   - **更关键的数据事实**：即使切换到更细粒度的 `success_occupancy` 与 `post_change_success_occupancy`，`in_order_age` 已几乎贴紧 `cadr_oracle_age` 天花板：
     - `fixed_delay_1/2/4/8`：两者逐位相等（26.95%–27.20%）；
     - `markov_switching`：27.20% vs 27.08%；
     - `ood_changepoint`（全回合 / 变点后）：27.03% vs 27.25% / **36.03% vs 36.33%**（`oracle − in_order_age` 仅 **0.30 pp**！）。
   - 这意味着在 PickCube 上**不存在任何可分辨地超越 `in_order_age` 的空间**。
2. **推荐处理方案（零重训，复用本地已有冻结权重）**：
   - **保留 PickCube，但重新定位其角色**：作为“分块扩散策略机制一致性 + 无害性”佐证，重点展示三组已有高分辨力证据：(a) `fixed_delay_8` 上风险率后验大幅优于原稿后验（`success_at_end` +27.5 pp，`success_occupancy` +7.78 pp）；(b) `ood_changepoint` 变点后占用率上 `in_order_age` 比 `full_hazard` 高 +8.83 pp（36.03% vs 27.20%），跨范式复现了窗口惯性机制；(c) 保留原稿的 `replan_every_step` 消融结论（证明分块一致性必要）。
   - **用本地已有冻结权重的更有分辨力任务承担主评测**：
     - **核心连续控制（3 个 MuJoCo 任务，5 seed 冻结权重全在）**：**Hopper**（不稳定、易摔倒终止）+ **Walker2d**（不稳定、易摔倒终止，原稿中时延退化极剧烈：direct 699 vs CADR 4189）+ **HalfCheetah**（**非终止任务，不会摔倒**！）。将 Hopper/Walker2d 与 HalfCheetah 对比，能直接检验“误差代价不对称是否源于终止失稳悬崖”，大幅拔高论文的科学深度！
     - **核心分块操作（1 个 ManiSkill 较难任务，5 seed 冻结权重全在）**：优先选 **StackCube**（原稿 `docs/CADR.pdf` Fig. 2 显示 `direct` 退化大、CADR-DP 在 fixed 1/2/4/8 与 changepoint 增益 +15 至 +70 pp 且未饱和在 100%，同时报告 `success_once`、`success_at_end` 与 `success_occupancy`）；**PegInsertionSide** 可作补充。
     - **Adroit 处理建议**：原稿中 Door 干净基线仅 3% 应坚决剔除；在 D+ 的精简聚焦叙事下，**不必强求覆盖 10 个任务**（作者偏好“聚焦一个点、逻辑闭环、不求面面俱到”）。若审稿人或作者希望保留手部灵巧操作代表，仅选 **Relocate** 或 **Hammer** 即可，放入“有更好”清单。

---

## Q4：最小实验计划（Colab Tesla T4）

> 硬件与时长基准（源自 `docs/revision/GEMINI_DIRECTION_BRIEF.md` §0 与 `docs/revision/notes/T6_design.md` §4）：
> - MuJoCo（Hopper / Walker2d / HalfCheetah）：1 个 `(method, seed)` × 12 场景 × 20 回合 ≈ **9–11 min**（~0.17 GPU-h）；
> - ManiSkill DP（StackCube / PickCube，chunk 8）：1 个 `(method, seed)` × 9 场景 × 20 回合 ≈ **30–45 min**（~0.60 GPU-h）；
> - MuJoCo 实测网络 trace 回放（5 条 trace × 3 倍率 = 15 场景 × 20 回合）：1 个 `(method, seed)` ≈ **12–15 min**（~0.22 GPU-h）。
> - 所有对比继续严格遵守同卡型（Tesla T4）、配对种子、零重训、先预注册后执行的纪律。

### 4.1 必须做（Must-Have，支撑 *Applied Intelligence* 投稿的最小闭环）

| 阶段 | 实验内容 | 涉及任务 / Seed / 方法 | 预注册通过/解释标准 | 预计 T4 时长 |
|---|---|---|---|---|
| **E1 机制闭环诊断（零代码改动）** | ① **D-M3a（CPU）**：扫描 $\tau \in \{8,12,24,48\}$ 与 `prior_strength` $\in \{0.2, 2.0\}$ 的分阶段推断偏置与泄漏率；<br>② **D-M3b（GPU）**：Hopper seed 101–102，4 重点场景 + `fixed_delay_8`，测试 $\tau=12$ vs $\tau=48$ 下的 `full_hazard` 与 `ack_map_hazard`；<br>③ **D-M2（GPU）**：Hopper seed 101–102，补跑 `cadr_oracle_age_offset`（±1, ±2）在 `fixed_delay_2` 与 `drifting_to_long_delay` 上的回报；<br>④ **D-M4（GPU）**：Hopper 1–16 步开环动力学误差曲线。 | Hopper seed 101–102（**不触碰留出 seed 103–105**） | **机制解释性标准**（非二元淘汰）：<br>- D-M3：若 $\tau=12$ 在 `markov` / `ood_changepoint` 明显减少低估偏置并提升 `ack_map_hazard`，即量化证实窗口惯性机制；<br>- D-M2：若 `fixed_delay_2` 与 `drifting` 上 $R(-1)-R(+1) < 0$（95% 区间上界 < 0），即完成“中短不对称区 vs 长时延地板区”双区间实证闭环。 | CPU 10 s + GPU **~0.7 h**（~40 min） |
| **E2 Hopper T10 选参（按 TASKS.md 原规）** | 在 seed 101–102、全部 12 场景上运行 `upper_quantile`：$\alpha \in \{0.50, 0.75, 0.90, 0.95\}$（注：$\alpha=1.0$ 已验证逐位等价 `in_order_age`，直接复用 P2a 归档）。<br>*(可选对照：若 E1 的 D-M3b 显示较小 $\tau$ 显著缓解滞后且无副作用，可在审稿确认后用固定新 $\tau$ 再定唯一 $\alpha$，但选参仍严格锁定在 seed 101–102)*。 | Hopper seed 101–102 × 4 个 $\alpha$ × 12 场景 × 20 回合 | 严格沿用 `TASKS.md` T10 预设规则：选在 4 个重点场景上 `upper_quantile − in_order_age` 配对差值均值最大的 $\alpha^*$（持平取较大 $\alpha$），写入 PR 锁定，**后续不改**。 | **~1.2 h**（8 × 9 min） |
| **E3 Hopper 留出独立检验 + M1 补齐** | 在留出 seed 103–105、全部 12 场景上运行锁定后的 `upper_quantile(α*)` 与 `ack_map_hazard`（与 P2a 已有同卡型 `full_hazard`、`full_legacy`、`no_censoring`、`in_order_age`、`cadr_oracle_age`、`direct` 配对）。 | Hopper seed 103–105 × 2 新方法 × 12 场景 × 20 回合（复用 P2a 同卡型 6 核心基线） | **分档预注册解释标准**：<br>- **强通过**：4 重点场景中至少 2 个 `upper_quantile(α*) − in_order_age` 95% 区间下界 > 0，且全 12 场景无显著为负；<br>- **区间通过（仍支撑 D+ 论文）**：在宽支撑/漂移场景（`ood_support_shift` / `drifting`）显著优于 `in_order_age`，且在全 12 场景上显著优于 `full_hazard` 并无明显落后于 `in_order_age` 的场景；<br>- **验证 M1**：`ack_map_hazard − full_hazard` 在 `fixed_delay_8` 与 `ood_support_shift` 上 5 seed 合并区间显著为正。 | **~0.9 h**（6 × 9 min） |
| **E4 跨动力学任务泛化（核心：不稳定双足 vs 非终止四足）** | **不重新调参**，直接用 Hopper 锁定的 $\alpha^*$，在 **Walker2d（5 seed）** 和 **HalfCheetah（5 seed）** 上跑核心 6 方法：`direct`、`full_legacy`、`full_hazard`、`in_order_age`、`upper_quantile(α*)`、`cadr_oracle_age`（另对 seed 101–102 补 `no_censoring` 与 `ack_map_hazard` 做机制复现）。 | Walker2d + HalfCheetah：核心 6 方法 × 5 seed = 60 配置；补充消融 2 方法 × 2 seed × 2 任务 = 8 配置（每配置 12 场景 × 20 回合） | - **跨任务验证**：Walker2d（不稳定双足）复现“误差代价不对称 & `in_order_age` 强于 `full_hazard`”，且 `upper_quantile(α*)` 显著优于 `full_hazard`、在至少 1–2 个非平稳/宽支撑场景优于或持平 `in_order_age`；<br>- **反面动力学对照**：检验 HalfCheetah（非终止任务）的 `full_hazard vs in_order_age` 差距是否明显弱于 Hopper/Walker2d，验证失稳机制。 | **~10.2–12.0 h**（68 × 9–11 min）<br>*(若先跑 3 seed 快速验证再补满 5 seed，前期仅需 ~6 h)* |
| **E5 分块扩散策略验证（PickCube 补 T10 + StackCube 2–3 seed）** | ① PickCube seed 101–102 补跑 `upper_quantile(α*)`（与 P2a 已有 6 方法配对，报 `success_once / success_at_end / success_occupancy / post_change_success_occupancy`）；<br>② **StackCube**（先 3 seed 101–103，9 场景 × 20 回合）跑 5 核心方法：`direct`、`full_hazard`、`in_order_age`、`upper_quantile(α*)`、`cadr_oracle_age`（若需 5 seed 完整矩阵见 §4.2）。 | PickCube 2 配置 + StackCube 15 配置 | - PickCube：确认 `upper_quantile(α*)` 在 3 项指标上无害且改善 `full_hazard` 的变点后占用率掉分；<br>- StackCube：验证在未饱和的扩散操作任务上，单年龄分位数相对 `direct` 与 `full_hazard` 的正向收益，并检验 `oracle − in_order_age` 是否有分辨力。 | **~8.5–11.5 h**（17 × 30–40 min）<br>*(若仅保留 PickCube T10 + StackCube 2 seed，可压缩至 ~6 h)* |

**“必须做”总预算汇总**：
- **最小完整版**（E1 + E2 + E3 + E4[Walker2d+HalfCheetah 5 seed] + E5[PickCube T10 + StackCube 2 seed]）：约 **18–21 GPU 小时**（可在 4–6 个 Colab T4 会话内稳步完成，且 E1–E3 仅需 **~2.8 GPU 小时** 即可完成全部 Hopper 机制与 T10 关口校验！）。
- **强烈建议分两步走**：先执行 **E1 + E2 + E3（仅 ~2.8 GPU 小时）**，由 Claude 审核 Hopper 的完整机制图谱与 T10 留出结果后，再启动 E4 / E5，避免任何盲目算力消耗。

### 4.2 有更好（Nice-to-Have，进一步冲高口碑或改投 JFI 时补齐）

| 编号 | 扩展内容 | 价值 | 预计 T4 时长 |
|---|---|---|---|
| **N1** | **实测 5G/WiFi 网络 trace 回放**（Hopper + Walker2d，5 seed，4 方法：`direct`、`full_hazard`、`in_order_age`、`upper_quantile(α*)`，5 条 trace × 3 倍率） | 将合成场景结论推广到真实突发性网络抖动，极大增强 *Applied Intelligence* 的应用说服力。 | ~9–10 h（40 × 14 min） |
| **N2** | **StackCube 补齐至 5 seed**（补 seed 104–105）+ **PegInsertionSide 3 seed** | 消除“操作任务 seed 数不足、无法做严格层次 bootstrap”的潜在审稿意见。 | ~12–15 h |
| **N3** | **动作抖动诊断（D-M5）**：记录各方法的逐回合动作总变差 $\text{TV}(a)$ 与变化步跳变幅值（Hopper seed 101–102） | 补齐机制拆解的最后一块拼图，做一张“年龄误差 vs 动作抖动 vs 闭环回报”归因表。 | ~0.5 h |
| **N4** | **ACK 滞后/丢包鲁棒性小测（T7 轻量版）**（仅在瞄准 *Journal of the Franklin Institute* 时考虑） | 回应原拒稿信对“$\ell=1$ 无丢包 ACK”的质疑：测试 $\ell \in \{2, 4\}$ 或 10% ACK 丢包下的性能退化曲线，或展示递推滤波推广。 | 需新设计与代码审核 + ~2–3 h |
| **N5** | **Adroit 代表任务（Relocate 或 Hammer，3–5 seed，不跑 Door）** | 仅在希望保留高维灵巧手任务多样性时加入；对 D+ 主故事非必需。 | ~4–6 h |

---

## 5. 给作者与 Claude 的立即可执行建议

1. **先做小步高信息量关口（~2.8 GPU 小时）**：不要直接铺开全矩阵，先批准执行 **E1（零代码机制诊断）+ E2（T10 选参）+ E3（Hopper 留出 + `ack_map_hazard` 补齐）**。
   - **特别提醒先跑 D-M3a（纯 CPU 10 秒）和 D-M3b（18 分钟 GPU）**：在锁定 T10 的 $\alpha^*$ 之前，先看清楚 `decay_time=48` 究竟把多少滞后误差转嫁给了后验。如果 $\tau=12$ 或 $\tau=16$ 在 seed 101–102 上能明显改善 `markov_switching` 和 `ood_changepoint` 且不伤害 `ood_support_shift`，建议向 Claude 申请一并评估“固定快遗忘 $\tau$ + 上分位数 $\alpha$”是否在留出 seed 上进一步拉开与 `in_order_age` 的差距（一切以预注册和留出隔离为前提）。
2. **立即在论文提纲上转向 D+ 叙事**：放弃“Censored ACK”标题卖点，转而以 **“精准推断反伤控制的三重机制 + 统一单年龄上分位数决策”** 为核心主线，并将目标首投锁定为 **Applied Intelligence**。
