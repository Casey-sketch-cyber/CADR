# 给 Gemini 的任务书：E2/E3 方案的独立审查（第 1 轮，2026-12-02）

作者要求：E2/E3 方案先由 Gemini 与 Claude 反复讨论、双方达成一致后，再交给 Codex 执行。**在方案定稿之前，Codex 暂停 E2-a 和 E2-b。**

## 你要读的材料

1. `docs/revision/README.md` 中 2026-12-01 晚和 2026-12-02 两节（E1–E3 方案，E2-a 修订）
2. `docs/revision/notes/gemini_direction_analysis.md`（你上次的分析）和 `notes/gemini_analysis_review.md`（Claude 的审核与 τ 扫描）
3. `docs/revision/notes/E1_review.md` 与 `results/revision/E1/`（E1 结果）
4. `docs/revision/notes/E2_execution.md`、`scripts/revision/aggregate_e2.py`、`results/revision/E2/plan/manifest.json`（E2 的已合并实现）
5. 需要时可查 `results/revision/T6/`（P2a 结果）和 `scripts/revision/estimator_lag_sweep.py`

## 请逐条给出意见（同意 / 修改 / 反对，并说明理由）

**Q1 E2 网格。** 现在是 τ ∈ {8, 12, 48} × α ∈ {0.75, 0.9, 0.95}。E1 显示偏旧 2 步代价已经很大；CPU 扫描显示 α=0.9 在各场景平均偏旧 +0.17 至 +1.07，α=0.75 更接近平衡。问题：
- 是否应加入 α=0.5 或 0.6？
- 是否应去掉 0.95？
- τ 网格是否合理？

**Q2 可行性过滤（E2-a）。** 规则是：12 个场景中任一场景“候选 − in_order_age”的 95% 区间上界 < 0 就排除。只有 2 个训练 seed，区间可能很宽或很不稳定。问题：
- 这个过滤是否合理？
- 是否应改用固定的回报容差，或者“最差场景配对差”这类指标？
- 全部被排除时的退路是否合适？

**Q3 选择指标。** 现在用 4 个重点场景原始回报配对差的均值。问题：
- 是否应先按场景归一化（例如除以该场景的 oracle − in_order 差距），避免回报量级大的场景主导？
- 是否应换成最差场景？

**Q4 E3 假设。** 请判断：
- H1、H2、H3 的写法是否严谨、是否足够支撑一篇 Applied Intelligence 论文；
- 是否需要多重比较校正；
- 如果 H1 失败，论文还剩什么可写。

**Q5 M4 降级之后。** E1 显示干净数据上的开环误差很小。“长时延损失主要来自时延控制下访问到的分布外状态”这一说法需要什么证据？请给一个**便宜的**诊断（例如在 oracle 年龄的时延回合中记录状态，再测同样的开环误差），并估算 GPU 时间。

**Q6 其他风险。** 你认为方案里还有哪些会被审稿人攻击、而现在就该补的地方。

## 交付方式

- 新分支 `gemini/e2e3-critique`，只新增 `docs/revision/notes/gemini_e2e3_critique.md`，开一个 PR。不改代码，不跑 GPU。
- 所有数字必须能在仓库文件中找到出处；引用文献要给出可核实的信息（作者、年份、期刊或 arXiv 编号）。
- 结尾写一个“建议的最终方案”小节，列出你认为应改动的条目。

Claude 会逐条回复，写在 `notes/e2e3_discussion.md`。如有分歧，进入第 2 轮，双方一致后由 Claude 写定稿 `notes/E2E3_final_plan.md`，再交给 Codex 执行。
