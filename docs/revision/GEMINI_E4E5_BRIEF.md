# 给 Gemini 的任务书：E4/E5 跨任务验证方案设计（第 1 轮，2026-12-04）

按作者要求，新方案先由 Gemini 与 Claude 讨论一致，再交给 Codex 执行。**定稿之前 Codex 不做 E4/E5。**

## 背景

E3 在 Hopper 留出 seed 上通过了全部预注册假设，结果见 `notes/E3_review.md`。锁定的规则是 `upper_quantile(τ=12, α=0.9)`。目标期刊是 Applied Intelligence。现在需要证明这个规则不只对 Hopper 有效。

## 你要读的材料

1. `docs/revision/notes/E3_review.md`、`notes/E2_review.md`、`notes/E2E3_final_plan.md`（尤其第 5 节）
2. `docs/revision/TASKS.md` 第 192 行附近（P3 跨任务的原始设想），以及 T10 中 DP 的实现方式（成员状态合并后，只调用一次扩散策略）
3. `docs/revision/DATA_RECOVERY.md`：哪些权重、数据集和 trace 可用
4. `configs/generated_formal_v1_*`：可用的任务有 Hopper、Walker2d、HalfCheetah（IQL）、Adroit 四个任务，以及 ManiSkill 的 PickCube、StackCube、PegInsertion（DP），每个任务都有 real_network 版本
5. `results/revision/T6/`：P2a 中 PickCube 的结果，其中 `success_once` 已经饱和

## 请设计并说明理由

**Q1 任务选择。** 在 GPU 预算约 15–20 T4 小时内，选哪些任务？至少要覆盖：
- 另一个 IQL 运动控制任务（Walker2d 或 HalfCheetah）；
- 一个 DP 操作任务（StackCube 或 PegInsertion）。

Adroit 是否值得加入？注意 HalfCheetah 不会摔倒，时延损失的形态可能不同。

**Q2 参数迁移。** 默认直接沿用 τ=12、α=0.9，不重新选参。这种做法是否合适？是否需要一个预先写好的“迁移失败”判定，以及失败时论文怎么写？

**Q3 每个任务的方法与场景。**
- 方法：最少需要哪些？建议 in_order、full_hazard(48)、upper_quantile、oracle、direct；能否复用 P2a 已有的结果？
- 场景：用全部 12 个合成场景，还是只用重点场景加固定时延？
- seed 与回合：几个 seed？每个场景多少回合？

**Q4 操作任务的指标。** PickCube 的 `success_once` 已经饱和。StackCube 或 PegInsertion 用什么端点更有分辨力（例如 `success_at_end`、成功占比、首次成功时间）？这个端点必须在跑之前固定。

**Q5 预注册假设。** 为 E4 写出假设和判定规则，与 E3 的风格一致：
- 一个跨任务的主假设，例如“在至少 k 个任务上不变差、在至少 m 个任务的重点场景上显著提升”；
- 族错误率怎么控制。

**Q6 真实网络 trace（E5）。** 5 条 trace（3 条 5G、2 条 WiFi）怎样用？
- 作为主证据还是补充？
- 时延分布是否在 0–32 范围内，是否需要截断或缩放？

**Q7 风险。** 审稿人最可能攻击跨任务部分的哪些地方？哪些现在就该补？

## 交付方式

- 新分支 `gemini/e4e5-design`，只新增 `docs/revision/notes/gemini_e4e5_design.md`，开 PR。不改代码，不跑 GPU。
- 所有数字要能在仓库文件中找到出处。
- 结尾写“建议方案”小节，包括任务表、方法表、假设和 GPU 时间估算。

之后 Claude 逐条回复（`notes/e4e5_discussion.md`），有分歧就进入第 2 轮；一致后由 Claude 写定稿 `notes/E4E5_final_plan.md`，再交给 Codex。
