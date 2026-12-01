# 给 Gemini 的方向分析任务书（2026-12-01）

> 你是本论文的独立分析者。请先读完本文件和下面列出的材料，再给出判断。**本任务只做分析，不改代码、不跑实验。**

## 0. 目标与约束

- **发表目标**：SCI 期刊，中科院**三区优先、四区可接受**，**非开放获取（订阅制）**。原稿曾投 Applied Soft Computing 被拒。
- **候选期刊**（Claude 2026-12-01 网上核实；两个分区版本可能差一区，以作者单位认可的版本为准）：

| 期刊 | 中科院 2025 升级版（大类） | 2026 新锐分区（大类） | 是否 OA | 备注 |
|---|---|---|---|---|
| Applied Intelligence（Springer） | 计算机科学 3 区 | 3 区 | 混合，非强制 OA | AI 方法与应用，**首选** |
| Journal of the Franklin Institute（Elsevier） | 计算机科学 3 区 | 2 区 | 未开放 | 控制、时延系统读者多，偏理论 |
| International Journal of Control, Automation and Systems | 计算机科学 4 区（2023 版为 3 区） | — | Gold OA 0% | 控制与机器人，四区备选 |
| International Journal of Adaptive Control and Signal Processing | 计算机科学 4 区 | 4 区 | 混合 | 四区备选 |

  已排除：Journal of Intelligent & Robotic Systems、Neural Processing Letters（已转为开放获取）；Engineering Applications of AI（1 区，太高）。

- **资源约束**：
  - 10 个任务 × 5 个 seed 的冻结权重都在，原则上不重训；
  - 实验在 Colab Tesla T4 上做，Hopper 每个（方法，seed）× 12 场景 × 20 回合约 9 分钟；
  - 已有代码支持的部署期变体见 `docs/revision/TASKS.md`。
- **作者偏好**：
  - 遇到不利结果要设法突破，不轻易缩小范围；
  - 论文聚焦一个点、逻辑闭环、写得清楚易读，不求面面俱到；
  - 欢迎提出比现有方案更好的新思路。

## 1. 必读材料（按顺序）

1. `docs/revision/REVIEW_2026-11-19.md`：被拒原因分析和第一版文献树（§2）。
2. `docs/revision/notes/P2a_decision.md`：P2a 结果。**风险率后验明显输给“按顺序到达”**；“删失”无作用；PickCube 在“至少成功一次”上饱和。还包括纯推断诊断：后验推年龄更准，但出错时偏向低估。
3. `results/revision/T6/`：P2a 全部汇总表（absolute / paired / decision.json）。
4. `docs/revision/notes/P2b1_decision.md` 与 `results/revision/P2b1/`：年龄偏移实验。**预注册判定未通过**（±1 只有 2/4 个场景通过，±2 有 3/4）。fixed_delay_4、markov、iid 中低估远比高估有害；fixed_delay_8、ood_support_shift 两个方向都触底（地板效应）。
5. `docs/revision/TASKS.md` 中的 T10（上分位数年龄决策，α=1 时退化为“按顺序到达”；已实现，尚未评测）。
6. 原稿 `docs/CADR.pdf`。

## 2. 文献树补充（在第一版基础上新增，请核实并扩展）

- **经典控制中的“时延宁可估大”**：Smith 预估器文献认为，一般工程做法是高估未知时延，但也存在低估更好的例子，取决于被控对象（Time-delay mismatch and the performance of predictor control schemes）。网络控制中也有用时延上界做 Smith 补偿的工作（Georges et al., arXiv cs/0609152）。
  → 我们的“不对称”在经典控制里有先例。论文的新意必须落在“隐藏年龄 + 学习型冻结策略”这一场景，以及分位数决策上。
- **保守智能体**（Lee et al., arXiv 2507.18992）：把随机时延统一补到最大时延，变成常数时延问题；与“永远取最老年龄”相近。
- **2026 年新出现的近邻工作**：
  - Decoupled Delay Compensation（arXiv 2605.26286）：给预训练多智能体策略加学习动力学滤波层，策略不变，处理多包同时到达和丢包。
  - Deep RL with Smith-Predictor Delay Compensation（arXiv 2611.00668）。
  - RAPAC-DP（arXiv 2608.15924）、Action ControlNet（2606.25985）：冻结扩散或 VLA 策略的执行时延补偿。
  → “冻结策略 + 即插即用补偿”本身已经不新，不能作为主卖点。
- 第一版文献树已有：DT-CORL、DFBT、Wikman 2026（不可观测随机时延）、Karamzade 2024/2026、无时间戳随机时延估计（Goodwin 2002；Yang–Fu–Zhang）、TCP-like ACK（Schenato 2007）、Real-Time Chunking。

## 3. 请回答的问题

**Q1 方向选择**：结合现有数据和文献，哪个故事最有希望发表在上表的三区期刊上？请至少比较以下选项，也欢迎提出新选项：
- **A**：直接做 T10（上分位数），用留出 seed 检验是否胜过“按顺序到达”。
- **B**：先换不触底的场景（如 fixed_delay_2、drifting）、用 seed 103–105 重做不对称检验，再做 T10。
- **C**：按情况切换的决策：中等时延偏向往老了估，长时延追求命中率（如根据后验熵或估计时延长度切换）。
- **D**：以“分析 + 简单方法”为主的论文：系统揭示冻结策略在隐藏观测年龄下的几个规律（按顺序到达是强基线、删失信息无用、年龄误差代价不对称、长时延下的地板效应），再给一个有依据的决策规则。
- 对每个选项说明：核心贡献一句话、与上述文献的区别、审稿人最可能的质疑、还需要的实验和 GPU 时长、失败风险。

**Q2 机制解释**：为什么后验推年龄更准，控制表现却更差？请提出几种可检验的解释，例如：
- 低估与高估的代价不对称；
- 多步 rollout 的模型误差随步长增长；
- 后验在相邻步之间跳动导致动作抖动；
- 估计器窗口在非平稳场景中滞后；
- 其他。

对每种解释，给出**只用现有权重和代码、不重训**就能做的诊断，并估计时长。

**Q3 论文叙事**：
- 给出推荐方向的标题草案、一句话贡献、引言的逻辑链（问题 → 缺口 → 发现 → 方法 → 证据）；
- 说明如何如实处理已失败的部分（删失主张、P2b-1 预注册未通过）；
- 说明 PickCube 的去留或替代方案。

**Q4 最小实验计划**：为推荐方向列出必需的实验清单、每项的预注册通过标准、Colab T4 估计时长，并区分“必须做”和“有更好”。

## 4. 交付方式

- 写成 `docs/revision/notes/gemini_direction_analysis.md`，用中文，结构按 Q1–Q4。
- 能用仓库数据支撑的结论注明来源文件；推测要标明是推测。
- 引用外部文献时给出链接，并核实它们确实存在、说的确实是你引用的内容。
- 如果你能直接操作仓库：新建分支 `gemini/direction-analysis`，只添加这一个文件，开 PR 交给 Claude 审核；不能操作的话，把全文交给作者转给 Claude。
