# CADR 修订工作区

被拒后的修订计划。分工：**执行 AI（当前为 Codex）实现与跑实验 → Claude 审核 PR 并合并 → 作者把关关键决策**。

| 文件 | 内容 |
|---|---|
| [REVIEW_2026-11-19.md](REVIEW_2026-11-19.md) | 被拒原因分析：设定可信度、年龄后验推导错误、缺失消融与基线、文献树、两条修改路线 |
| [TASKS.md](TASKS.md) | **执行 AI 从这里开始**：工作规则、分阶段计划（P0–P4）、任务 T1–T9 的规格与验收标准 |
| [DATA_RECOVERY.md](DATA_RECOVERY.md) | 恢复方案：权重和 trace 全在本地，只需重新下载 Minari 数据和 ManiSkill 演示 |
| [handoff/](handoff/) | 作者本地的恢复交接说明，以及权重和数据的逐文件索引（路径、字节数、SHA-256） |
| [REVIEW_CHECKLIST.md](REVIEW_CHECKLIST.md) | Claude 审核 PR 时使用的检查清单 |
| [`scripts/revision/age_posterior_check.py`](../../scripts/revision/age_posterior_check.py) | 年龄后验验证仿真（CPU，几秒钟） |

## 当前状态（2026-11-24 下午）

- [x] 问题分析与文献树（第一版）
- [x] P0 恢复（seed 101）
- [x] P1 代码全部合并：T1、T2、T3、T4、T5、T8b
- [x] **T0 关口通过**：
  - T0b（#11）：同一张卡上只改动力学精度，差异量级与跨 GPU 时相当，确认是数值敏感性；
  - T0a（#14）：同一张 T4、同一会话，P1 合入前后 legacy 配置 1020/1020 回合逐位一致（Hopper 480，PickCube 540）
- [x] T6 设计（#13）已合并，**有条件批准**，修改见下方
- [x] T6-runner（#16）已合并：单方法入口、state_mean、ensemble_members、批量运行器、汇总脚本。已在 T4 上验证与旧入口逐位等价（24/24），无时延自检通过
- [x] P2a 已完成（#18），T6 小修已合并（#19）。**决策：路线 A 按预注册标准未通过**，原因诊断见 [notes/P2a_decision.md](notes/P2a_decision.md)
- [x] P2a 决策报告已按修正后的规则重新生成（#23），结论与 Claude 判定一致
- [x] P2b-1 已完成（#28）：**预注册判定未通过**（±1 只有 2/4 个场景通过，±2 有 3/4）。可测场景中不对称很明显，长时延场景存在地板效应，见 [notes/P2b1_decision.md](notes/P2b1_decision.md)
- [x] Gemini 方向分析（#31）已完成并经 Claude 核实：[notes/gemini_direction_analysis.md](notes/gemini_direction_analysis.md)、[notes/gemini_analysis_review.md](notes/gemini_analysis_review.md)
- [ ] **E1–E3（Hopper 机制诊断 + 选参 + 留出检验）：E1 已完成，E2 进行中**
- [ ] **新主线（作者 2026-11-25 确认）：T10 偏向陈旧的年龄决策**，取后验上分位数，“按顺序到达”是 α=1 的特例。T10-code 已合并（#24）；T10-run 等 P2b-1 结果
- [ ] P3 完整矩阵、trace 与其余消融
- [ ] P4 论文重写

## 执行 AI 当前待办（Claude 2026-12-08，优先于以下各节）

- [x] **全部实验完成。** E6 留出检验（#73）：H1（HalfCheetah 扭转）通过，H2 通过，H2b 未通过。E4 最终汇总（#72）：`C_incomplete_no_stackcube`。审核见 [notes/E6_holdout_review.md](notes/E6_holdout_review.md)。
- [x] Gemini StackCube 补充实验设计（#77）已核对，定稿见 [notes/StackCube_v2_final_plan.md](notes/StackCube_v2_final_plan.md)。
- [x] 第 1 步重训（#81）通过，新动力学模型已锁定，锁文件 SHA-256 为 `6ced0f97…`，见定稿第 6 节。
- [x] 第 2 步主实验（#86）：`SC_safe_parity`。第 3 步校准（#85）：**锁定 α̂_StackCube = 0.50**，SC-E6-H0 成立。详见定稿第 7 节。
- [x] 第 4 步 StackCube E6 留出检验（#88）：SC-E6-H1、SC-E6-H2 均未通过；uq(0.50) 和 uq(0.90) 都显著优于 full_hazard(24)。**所有实验全部完成**，四任务 E6 汇总见定稿第 8 节。
- [ ] **论文写作（作者决定由 Gemini 执笔，Claude 审核）**：按 [GEMINI_PAPER_BRIEF.md](GEMINI_PAPER_BRIEF.md) 执行。第 1 步完成 `docs/PAPER_STORY.md` 和 `paper/references.bib`（分支 `gemini/paper-story`）。Codex 暂无任务。
- [ ] ~~旧条目~~ **Codex 执行 StackCube 补充实验**：先做第 1 步重训（`codex/stackcube-v2-retrain`），审核锁定后，第 2 步主实验与第 3 步 E6 校准可以并行，第 4 步留出检验等 α̂ 锁定后再做。每步先交实现 PR，经 Claude 审核后再运行。
- [ ] 论文写作：StackCube 补充实验完成后开始，**必须遵循作者的写作规范仓库 https://github.com/Casey-sketch-cyber/paperwrite**。实验阶段不讨论论文表述。

## 执行 AI 当前待办（Claude 2026-12-07 深夜，优先于以下各节）

- [x] StackCube 等价检验（#69）：4 个 seed 超过 0.1% 门槛，判为**不等价**，正式放弃 StackCube。
- [x] E6 第一阶段（#70）：**锁定 α̂：Hopper 0.75、Walker2d 0.65、HalfCheetah 0.40**；E6-H0 成立。审核见 [notes/E6_calibration_review.md](notes/E6_calibration_review.md)。
- [ ] **Codex**：
  1. 运行 E6 第二阶段（4,680 回合），结果单独开 PR；
  2. 按 `C_incomplete_no_stackcube` 生成 E4 的最终汇总，单独开 PR。

## 执行 AI 当前待办（Claude 2026-12-07 晚，E6 定稿，优先于以下各节）

- [x] Claude 与 Gemini 两轮讨论（#63、#64、#65）达成一致，定稿见 [notes/E6_final_plan.md](notes/E6_final_plan.md)。
- [ ] **Codex 执行两条并行线**，每步先交实现 PR，经 Claude 审核后再运行：
  1. `codex/E4-stackcube-equivalence`：StackCube 内容等价检验（以全量验证 MSE 复算为决定性判据），以及 `aggregate_e4.py` 的情形 D/C 映射。
  2. `codex/E6-impl`：代价比定 α 实验。第一阶段在 seed 101/102 上校准，算出 α̂ 后由 Claude 锁定；第二阶段在 seed 103–105 上、用全新评测种子做留出检验。

## 执行 AI 当前待办（Claude 2026-12-07，优先于以下各节）

- [x] E5（#59）：三条预注册判定全部通过。E4 MuJoCo 部分（#60）：Walker2d 安全持平，未达到显著提升门槛；HalfCheetah 方向性预测成立，但触发 F2。审核见 [notes/E4E5_interim_review.md](notes/E4E5_interim_review.md)。
- [ ] **StackCube 阻塞**：原始演示 HDF5 无法恢复。**Codex 暂停 StackCube**，等方案定稿。
- [x] Gemini 第 1 轮分析（#63）已合并；Claude 第 1 轮回复见 [notes/e4_stackcube_discussion.md](notes/e4_stackcube_discussion.md)。
- [ ] **Gemini 第 2 轮**：回应 3 个分歧和 E6 补充细节（分支 `gemini/e4-stackcube-round2`）。定稿后由 Claude 写 `notes/E6_final_plan.md`，再交 Codex。

## 执行 AI 当前待办（Claude 2026-12-04 晚，E4/E5 方案定稿，优先于以下各节）

- [x] Claude 与 Gemini 两轮讨论（#51、#52、#53）达成一致，定稿见 [notes/E4E5_final_plan.md](notes/E4E5_final_plan.md)。
- [x] E4、E5 实现（#55、#56）已审核合并。
- [ ] **Codex 正式运行 E4、E5**：StackCube 需先恢复转换演示数据并核对 SHA-256；结果按 E4、E5 分别开 PR。
- [ ] ~~旧步骤~~：
  1. 先交 E4 实现 PR（分支 `codex/E4-impl`）和 E5 实现 PR（分支 `codex/E5-impl`）。E5 的 PR 需附 trace 分布审计表，trace 文件由作者上传到 Colab。
  2. 两个 PR 经 Claude 审核合并后，再在 T4 上正式运行，结果按模块分别开 PR。
- [ ] 论文写作：按作者要求，等 E4/E5 结果审核完成后再开始。

## 执行 AI 当前待办（Claude 2026-12-04，优先于以下各节）

- [x] **E3 留出检验（#49）：H1、H2、H3 全部通过**，论文走“新规则优于按顺序到达”的主线。审核、绝对回报与四阶拆解见 [notes/E3_review.md](notes/E3_review.md)。
- [x] Gemini 第 1 轮 E4/E5 设计（#51）已合并；Claude 第 1 轮回复见 [notes/e4e5_discussion.md](notes/e4e5_discussion.md)。
- [ ] **Gemini 第 2 轮**：回应 `e4e5_discussion.md` 中的 3 个分歧和方向性预测（分支 `gemini/e4e5-round2`）。
- [ ] **Codex 暂停**，等 E4/E5 方案经 Gemini 与 Claude 讨论定稿后再执行。

## 执行 AI 当前待办（Claude 2026-12-03，优先于以下各节）

- [x] E2-b（#46）与 D-M4′（#45）已合并。**锁定 τ* = 12，α* = 0.90**，不再修改。审核与机制拆解见 [notes/E2_review.md](notes/E2_review.md)。
- [ ] **E3 实现/配置 PR**（分支 `codex/E3-holdout`），按 [notes/E2E3_final_plan.md](notes/E2E3_final_plan.md) 第 4 节：
  - seed 103/104/105，12 个场景，每场景 20 回合，只在 T4 上运行。
  - 因为 τ* ≠ 48，新跑 4 个方法：`upper_quantile(τ=12, α=0.9)`、`ack_map_hazard(τ=48)`、`full_hazard(τ=12)`、`ack_map_hazard(τ=12)`，共 2880 回合。
  - 复用 P2a 的 `in_order_age`、`full_hazard(48)`、`full_legacy`、`cadr_oracle_age`、`direct`。
  - 会话逐位预检：seed 103 × `fixed_delay_8` × `in_order_age` 的 20 回合。
  - 汇总脚本实现 H1（Rüger 4 取 2，加 12 场景上界不低于 −100）、H2（4 取 3）、H3（5 seed 合并，fixed_delay_8 与 ood_support_shift）的判定和四阶拆解表。判定逻辑写成代码并附单元测试，**在跑任何留出回合之前合并**。
  - 不改动锁定参数和假设定义；规范之外的设计问题在 PR 中提问。
- [ ] E3 实现经 Claude 审核合并后，再在 T4 上正式运行，结果单独开 PR。

## 执行 AI 当前待办（Claude 2026-12-02 下午，E2/E3 方案定稿，优先于以下各节）

- [x] Claude 与 Gemini 两轮讨论（#39、#40、#41）达成一致，定稿见 [notes/E2E3_final_plan.md](notes/E2E3_final_plan.md)。该定稿**取代**下面两节中关于 E2/E3 的具体条款（网格、过滤规则、E3 假设）。
- [ ] **Codex 恢复执行**，顺序如下，每步先交 PR、经 Claude 审核后再跑：
  1. E2-a 实现修订（分支 `codex/E2a-final-plan`）
  2. D-M4′ 诊断实现（分支 `codex/E2-dm4prime`）
  3. E2-b 正式选参，可与 D-M4′ 在同一 T4 会话中运行
  4. E3 留出检验，等 (τ*, α*) 锁定后进行

## 执行 AI 当前待办（Claude 2026-12-02 审核结论，优先于以下各节）

- [x] E1 实现（#34）与结果（#35）已合并。M2（偏小代价远大于偏大）在去掉开局截断后成立；动力学开环误差很小（M4 降级）。审核见 [notes/E1_review.md](notes/E1_review.md)。
- [x] E2 实现与配置（#36）已合并。
- [ ] ~~E2-a（旧版，已被定稿取代）~~：按 `notes/E1_review.md` 末节，在 `aggregate_e2.py` 的选择规则前加入可行性过滤（12 个场景中任一场景“候选 − in_order_age”的 95% 配对层次 bootstrap 区间上界 < 0，即排除该组合；全部被排除时退回原规则并标注）。`selection.json` 记录过滤前后的排名和每组被排除的场景。附单元测试，并更新 `E2_execution.md`。只改汇总，不改评测配置，因此计划 SHA 应保持不变；若有变化请说明。
- [ ] **E2-b**：E2-a 合并后，在 Colab T4 上正式运行 E2，汇总与 `selection.json` 单独开 PR，(τ*, α*) 经 Claude 审核后锁定。

## 执行 AI 当前待办（Claude 2026-12-01 晚，作者已确认，立即执行；优先于以下各节）

方向：采纳 Gemini 的 D+（见 `notes/gemini_analysis_review.md` §3）。以下三步只用 Hopper，全部在同一类 GPU（Tesla T4）上跑，约 5 GPU 小时。**作者已确认（2026-12-01），可以开始。**每一步先交实现或配置 PR，Claude 审核后再跑。

### E1 机制诊断（seed 101/102，不碰 103–105）
1. **D-M2′ 偏移补充**：在 `fixed_delay_2`、`drifting_to_long_delay` 上跑 `cadr_oracle_age_offset` 的 ±1、±2。新增配置项 `oracle_age_offset_start="first_arrival"`：第一个包到达之前不施加偏移，以去掉开局截断混杂。默认值保持原行为，加测试证明默认路径逐位不变。同时报告实际平均偏移和截断比例。
2. **D-M4 动力学开环误差**：在干净轨迹上评估 Hopper 动力学集成 1–16 步开环预测的归一化误差，画出“步长 vs 误差”曲线。
3. D-M3a 已由 Claude 在 CPU 上完成，不需要重跑。

### E2 选参（seed 101/102，Hopper 全部 12 个场景，各 20 回合）
- 方法 `upper_quantile`，网格 τ（`posterior_decay_time`）∈ {8, 12, 48} × α ∈ {0.75, 0.9, 0.95}，共 9 个配置。
- 另跑 τ=12 的 `ack_map_hazard` 和 `full_hazard` 各一个，作为机制对照。
- **选择规则（预注册，选后锁死）**：取 4 个重点场景（drifting_to_long_delay、markov_switching、ood_support_shift、ood_changepoint）上“规则 − in_order_age”配对差值均值最大的 (τ, α)。持平时先取较大的 α，再取较大的 τ。结果写进 PR，之后不再改动。

### E3 留出检验（seed 103/104/105，各 20 回合，12 个场景）
- 新跑：锁定的 `upper_quantile(τ*, α*)`，以及 `ack_map_hazard`（τ=48）。
- 复用 P2a 中同为 T4 的 `in_order_age`、`full_hazard`、`full_legacy`、`cadr_oracle_age`、`direct`。开跑前做一次会话预检：重跑 seed 103 × `fixed_delay_8` × `in_order_age` 的 20 回合，必须与归档逐位一致。
- **预注册假设**：
  - **H1（主）**：`规则 − in_order_age` 在 4 个重点场景中至少 2 个的区间下界 > 0，且全部 12 个场景中没有区间上界 < 0 的场景。
  - **H2（次）**：`规则 − full_hazard` 在 4 个重点场景中至少 3 个的区间下界 > 0。
  - **H3（次，机制 M1）**：`ack_map_hazard − full_hazard` 合并 5 个 seed 后，在 fixed_delay_8 和 ood_support_shift 上区间下界 > 0。
- 论文结论按实际通过的假设来写：
  - H1 通过：新规则优于“按顺序到达”；
  - H1 不通过但 H2 通过：新规则修复了后验平均的问题，“按顺序到达”在某些场景中仍然最好，如实说明适用边界。
- 汇总单独开 PR，结论由 Claude 审核。E4/E5（Walker2d、HalfCheetah、StackCube）等 E3 审核后再定。

## 执行 AI 当前待办（Claude 2026-12-01，优先于以下各节）

P2b-1 的预注册判定未通过。按 T10 规格，**T10-run 暂停，不要开始**。作者决定先由 Gemini 按 [GEMINI_DIRECTION_BRIEF.md](GEMINI_DIRECTION_BRIEF.md) 做方向分析，Claude 审核后再定下一步。在此之前，执行 AI 不需要做任何新的实验。

## 执行 AI 当前待办（Claude 2026-11-25 晚审核结论，优先于以下各节）

1. **P2b-1 判定场景修改（优先于 #22 的设计文档）**：
   - 原因：偏移在年龄 0 处截断。`iid_in_support` 的真实年龄大多是 0 或 1，−1、−2 的偏移大部分会被截回原值，“低估”组实际犯错的次数远少于“高估”组，比较不对等，而且会偏向否定假设。
   - 判定场景改为 `fixed_delay_4`、`fixed_delay_8`、`markov_switching`、`ood_support_shift`（真实年龄 ≥ 8，两个方向都不截断）。通过标准不变：每个偏移对在 4 个场景中至少 3 个配对差值区间上界 < 0，两组都满足。
   - `iid_in_support` 仍然要跑，只作描述性结果，不计入判定。
   - 每个“偏移 × 场景”都要报告：**实际施加的平均偏移**，以及**因截断而没有偏移的步数比例**。
   - 由于加了 `ood_support_shift`，零偏移对照也要补上：从 P2a 归档中取 seed 101/102 的 `cadr_oracle_age` × `ood_support_shift`（各 20 回合），按同样的方式配对。
   - **会话一致性检查**：在本次会话里，用新方法、偏移 0，重跑 seed 101 × `fixed_delay_8` 的 20 回合，与 P2a 归档的 `cadr_oracle_age` 逐回合比对，必须逐位一致；不一致就先停下。
2. **P2b-1 实现已合并（#26），现在开跑**：按 `results/revision/P2b1/plan/manifest.json` 执行，会话预检逐位通过后再跑带偏移的配置。跑完后把汇总结果单独开 PR 提交。结论由 Claude 审核，不要自行开始 T10-run。
3. **T10 的 DP 约定（答复 #24）**：确认 DP 沿用“先对成员状态加权平均，再调用一次扩散模型”。这与 DP 现有的 MAP 和“按顺序到达”一致，也保证 α=1 时逐位等价。TASKS.md 中“对 M 个成员的动作取平均”只适用于 IQL 路径。
4. T10-run 仍须等 P2b-1 的结果。

## 执行 AI 当前待办（Claude 2026-11-25 审核结论，优先于以下各节）

先读 [notes/P2a_decision.md](notes/P2a_decision.md)。

1. **重新生成 P2a 决策报告**：用合并 #19 之后的 `aggregate_t6.py` 重新生成 `report.md` 和决策 JSON，提交到 `results/revision/T6/`，单独开一个小 PR。预期 `route_a_criteria_met=false`。
2. **P2b-1 不对称性检验（先交设计 PR，审核后再跑）**：
   - **新方法**：特权诊断方法 `cadr_oracle_age_offset`，配置项 `oracle_age_offset ∈ {-2, -1, +1, +2}`。每一步使用的年龄 = clip(真实年龄 + offset, 0, min(t, max_delay))，其余与 `cadr_oracle_age` 完全相同，结果标注 privileged。
   - **范围**：Hopper seed 101/102；场景 `fixed_delay_4`、`fixed_delay_8`、`iid_in_support`、`markov_switching`；每个配置 20 回合，同一类 GPU。用已有的 `cadr_oracle_age`（offset 0）作对照。
   - **预注册预测**：offset −1 的回报低于 +1，且 4 个场景中至少 3 个配对差值区间不跨零；−2 与 +2 同理。不成立的话，不对称假设被否定，如实报告。
   - 设计 PR 写明方法实现、配置清单、回合数和预计 GPU 时长（估计 1–2 小时）。
3. **T10（新主线，作者已确认）**：规格见 TASKS.md「T10」。
   - **T10-code 现在就可以开始**，与 P2b-1 并行，单独开 PR；
   - **T10-run 必须等 P2b-1 的预注册预测成立后再开始**。不成立的话，停下来报告。

## 执行 AI 当前待办（Claude 2026-11-24 傍晚审核结论，优先于下一节）

1. **P2a 可以开跑**，按 `results/revision/T6/p2a_plan.json` 的 7 个批次执行。决策只认 Hopper 5 个 seed 的结果，**这 5 个批次必须用同一类 GPU**，否则汇总脚本会判为数据不足。
2. **开跑的同时交一个小 PR `codex/T6-followups`**（不影响运行，但要在生成决策报告前合并）：
   - `assess_decision` 中“新后验不比旧后验显著差”这一条，`route_a_criteria_met` 要按**全部 12 个场景**判断，与 §D 的预注册一致；当前只检查了 4 个重点场景。
   - 把 `docs/revision/handoff/data_index.csv` 中 Hopper `metadata.json` 那一行恢复成交接原样。补算的 SHA-256 放到单独的补充索引（如 `docs/revision/handoff/supplemental_hashes.csv`），注明计算日期、来源文件和计算方式，`prepare_t6.py` 同时读取两份。交接文件是作者本地的原始记录，不要改动。
3. 跑完后提交 `results/revision/T6/` 的汇总（absolute、paired、timing、clean checks、report.md 和决策 JSON）。决策结论由 Claude 审核后再定，执行 AI 不要自行判断走哪条路线。

## 执行 AI 当前待办（Claude 2026-11-24 下午审核结论）

T6 设计整体批准：配对、目录、统计方法、对四个问题的回答方式都可以照做。以下几点优先于设计文档。

### A. 缩小 P2 规模：先跑能回答四个问题的部分（P2a）

原设计是 21–37 GPU 小时，P2 作为决策关口用不了这么多。改为：

| 批次 | 任务 | 方法 | 训练 seed |
|---|---|---|---|
| P2a-1 | Hopper | 设计中的全部 14 个变体 | 101, 102 |
| P2a-2 | Hopper | 核心 6 个：`full_hazard`、`full_legacy`、`no_censoring`、`in_order_age`、`cadr_oracle_age`、`direct` | 103, 104, 105（先按 DATA_RECOVERY 恢复并校验这 3 个 seed 的权重） |
| P2a-3 | PickCube | 同样的核心 6 个 | 101, 102 |

- 估计约 11–18 GPU 小时。PickCube 每个 seed 约 3–4.5 小时，可以在一个 Colab 会话内跑完同一卡型的一整批。
- Hopper 加到 5 个 seed 的理由：T0b 显示单回合结果对微小扰动非常敏感，只有 2 个 seed 时层次 bootstrap 几乎退化。Hopper 便宜，补 seed 的性价比最高。
- 推迟到关口之后（P3）：PickCube 的其余 7 个变体、`replan_every_step`（单这一项就要 7–11.5 小时，且与四个问题无关）、分段诊断。

### B. 开跑前先交一个代码 PR：`codex/T6-runner`

内容：`aggregation=state_mean`、Hopper 的 `ensemble_members`、按方法单独运行的入口（避免每个配置都重跑 direct），以及 §3 的批次清单。验收：
1. **单方法入口等价**：同一会话下，在 Hopper 和 PickCube 各取 2 个场景 × 3 个回合，新入口与现有入口逐回合逐位一致。
2. **MAP 复用获批**：`aggregation=map` 定义为“argmax 年龄，再对 M 个成员的 actor 动作取平均”，复用 `ack_map_hazard` 这一行。要用固定输入证明两者逐位相同；不另设“MAP 年龄下先平均状态”的实验。
3. **无时延一致性自检**：在 `clean_delay_0` 中，所有使用内容约束和 ACK 的变体（含 oracle）应与 direct 逐位一致。`fixed_horizon_*` 不读 ACK，预期不一致，属正常；`no_content` 如果不一致，如实记录原因。这项检查要写进结果报告。
4. PickCube 的原生崩溃（`gilstate_tss_set`）：每个（方法，seed）用单独进程跑，保留 `--resume`，记录崩溃和续跑次数。

### C. 统计口径补充

- 每个场景都列出各 seed 各自的差值。只有 2 个 seed 的 PickCube 结果只看方向，不下显著性结论。
- Hopper 主表用原始回报；附表加历史 D4RL 刻度的描述列，标注“按旧环境参考值重标度”。

### D. 决策标准（开跑前定下，避免事后挑场景）

判断依据是 Hopper 5 个 seed 的结果，PickCube 用来看方向是否一致。关注的场景：`drifting_to_long_delay`、`markov_switching`、`ood_support_shift`、`ood_changepoint`。

1. **路线 A 继续的条件**：在上述场景中，至少两个场景的 `full_hazard − in_order_age` 区间不跨零且为正，其余场景没有明显为负；同时 `full_hazard − full_legacy` 不显著为负。
2. **“删失”能否作为卖点**：`full_hazard − no_censoring` 在至少一个长时延场景区间为正，才在标题和贡献里保留“censored”；全部接近 0 的话，改写贡献表述。
3. **触发路线 B 讨论**：`full_hazard ≈ in_order_age` 在全部场景都成立，也就是说时延统计没有带来可辨的收益。
4. **oracle 差距**：`cadr_oracle_age − full_hazard` 仍很大，说明还有改进空间；接近 0 的话，主要瓶颈在动力学模型而不在年龄推断。这两种情况都如实写进论文。

## 待作者确认

1. 下一个目标期刊（上一次投的是 Applied Soft Computing）。
2. 执行 AI 在哪台机器上运行。当前 P0/T0 用的是 Colab L4。**之后 P2/P3 的所有对比要固定在同一类硬件上**，换机器就要重做 T0a。
