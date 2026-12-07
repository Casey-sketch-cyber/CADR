# 给 Gemini 的任务书：StackCube 数据阻塞与 E4 结论（第 1 轮，2026-12-07）

按作者要求，问题先由 Gemini 详细分析、提出方案，与 Claude 讨论一致后再交 Codex 执行。**定稿之前 Codex 不运行 StackCube。**

## 背景

请先读：
1. `docs/revision/notes/E4E5_interim_review.md`（E5 与 E4 MuJoCo 部分的结果和 Claude 的解读）
2. `results/revision/E4/mujoco/` 与 `results/revision/E5/` 的汇总表
3. `docs/revision/notes/E4E5_final_plan.md`（锁定的判定和写法）
4. PR #60 的描述（StackCube 原始 HDF5 无法恢复，重新生成的两个文件 SHA-256 都不一致）
5. `src/dt_corl_delay/evaluate_maniskill_cadr_diffusion.py`、`maniskill_diffusion.py` 中对数据集的使用（`load_offline_transitions`、`load_official_diffusion_agent(dataset_path=...)`、`state_mean`/`state_std`），以及 `docs/revision/DATA_RECOVERY.md`

**硬性约束**：已锁定的假设、门槛和写法一律不改。凡是在看到结果之后新增的分析，都必须标为“探索性”。

## 请分析并给出方案

**补充（2026-12-07，作者确认）**：原始 StackCube HDF5 在作者本机上也找不到了，只能走“内容等价检验”或“统一使用新数据”这两条路。

**Q1 StackCube 能否在“内容等价”的前提下运行？**
- 评测流程实际从演示数据中读取哪些量？逐项列出，并说明哪些会影响回合结果。
- 请设计一个**在跑任何 StackCube 回合之前**就能完成的等价性检验。思路举例：比较重新生成的数据与冻结检查点中保存的归一化统计量（如果动力学检查点或 DP 检查点里有）；或比较两份重新生成文件之间逐个数组的差异，判断不一致是否只来自 HDF5 容器元数据。
- 给出明确的通过/失败标准，以及失败时的处理方式。

**Q2 StackCube 最终无法运行时，E4-H1 如何报告？**
- 现有规则下，Walker2d 在 Holm–Rüger 的第 1 步（0/4）和第 2 步（95% 下 1/4）都不通过。请说明在 StackCube 缺失的情况下，E4-H1 应写成“不通过”还是“无法按计划评估”，以及论文应如何如实表述。
- 这个处理必须在看到任何 StackCube 结果之前确定。

**Q3 结果组合的写法补定。** 现有代码会把“Walker2d 安全持平 + StackCube 确证”判为 unmapped。请为以下两种组合预先写好论文写法：
- Walker2d 安全持平，StackCube 确证；
- Walker2d 安全持平，StackCube 持平或缺失。

**Q4 论文故事的调整。** 结合 Hopper（E3 显著）、Walker2d（安全持平，重点场景均值 +156）、HalfCheetah（方向性预测成立，但旧的平均方法更好）和真实 trace（大幅优于 direct 和旧方法，与 in_order 持平）：
- 主线该怎么讲才既真实又有价值？
- “成本不对称决定最优分位数，会摔倒的任务宜偏旧，不会摔倒的任务不宜”能否作为核心论点？要支撑它，还缺什么证据？例如能否用现有数据，按 E1 的方式估计 HalfCheetah 的代价比？这样的分析只能是探索性的。
- 题目和贡献的措辞需要怎样收缩？

**Q5 是否需要补实验？** Claude 倾向于优先考虑一个方向：把 E1 的年龄偏移实验扩展到 Walker2d 和 HalfCheetah，测出各任务的代价比，由 α* = c_低估 / (c_低估 + c_高估) 预测各任务的最优分位数，再在新的留出 seed 上做预注册检验，看“按代价比设定 α”能否在 HalfCheetah 上不再输给平均法，同时在会摔倒的任务上保持优势。这能把 HalfCheetah 的反例变成理论的正面证据。请评估它的可行性、风险和预注册方式，也可以提出更好的方案。

原问题： 作者的偏好是遇到不利结果时设法突破，而不是简单缩小范围；计算资源也充足。请提出你认为最有价值的 1–2 个补充实验，说明它要回答的问题、预注册方式、成本估算，以及它会如何改变论文。

## 交付方式

- 新分支 `gemini/e4-stackcube-analysis`，只新增 `docs/revision/notes/gemini_e4_stackcube_analysis.md`，开 PR。不改代码，不跑 GPU。
- 所有数字要能在仓库文件中找到出处。
- 结尾写“建议方案”小节，列出可以直接交给 Codex 执行的步骤。

之后 Claude 逐条回复（`notes/e4_stackcube_discussion.md`），有分歧就进入第 2 轮，一致后再交 Codex。
