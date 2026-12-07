# E6 定稿：StackCube 等价检验、E4 写法补定与代价比定 α 实验（Claude 与 Gemini 两轮讨论后一致，2026-12-07）

讨论过程见 [gemini_e4_stackcube_analysis.md](gemini_e4_stackcube_analysis.md) 和 [e4_stackcube_discussion.md](e4_stackcube_discussion.md)，相关 PR 为 #63、#64、#65。

## 0. 通用规则

- E4/E5 已锁定的假设、门槛和写法一律不改。本文件只做两件事：补充 E4 中尚未覆盖的情形；新增一个独立的、预注册的 E6 阶段。
- 只在 Colab Tesla T4 上运行。不提交原始轨迹、检查点或数据。
- 统计方法统一使用 P2a 的配对层次 bootstrap：先抽 seed、再抽回合，10,000 次重采样，随机种子 20261124。
- 每一步先交实现 PR，经 Claude 审核合并后再正式运行；结果单独开 PR。
- E6 是在看到 E4 结果之后提出的后续研究。论文中必须如实说明这一点，并说明为避免数据窥探所采取的措施：校准 seed 与检验 seed 分离，并且使用全新的评测种子。

## 1. StackCube 内容等价检验（先做，在任何 StackCube 回合之前）

**决定性判据**：以下三条必须同时满足。

1. 两份重新生成的文件 A、B：轨迹键、回合数、转移数、维度和 `obs` 逐数组字节完全一致。
2. 对 seed 101–105 的 5 个冻结动力学模型逐一执行：用文件 A 计算 `state_mean`/`state_std`，在 CUDA 上按 `seed + 303` 复现回合划分，再用冻结权重重算全量验证指标。
   - 训练/验证的回合数和转移数，必须与归档 `summary.json` 中的 `episode_split` **完全相同**；
   - `dynamics_validation.validation_mse` 与归档值的相对差 ≤ 0.1%。
   - 同时报告 `validation_multistep_mse` 的相对差，作为交叉印证。
3. 若归档 `summary.json` 缺失或字段不全，判为“无法验证”，按“不等价”处理。

**辅助证据（不参与判定）**：
- 与 `run_manifest.json` 核对结构元数据；
- 在 seed 101 × `fixed_delay_4` × `full_legacy` 上跑 20 回合，与 v1 归档做描述性对照。v1 用的是不同硬件，不要求一致。

**结果处理**：
- **通过**：以 `regenerated_content_equivalent` 状态锁定文件 A 的新 SHA-256，按 `E4E5_final_plan.md` 运行 StackCube（1,100 回合）。论文附录如实说明原文件遗失，以及等价检验的结果。
- **不通过**：正式放弃 StackCube，不用新数据重训模型。

## 2. E4 写法补定（在看到任何 StackCube 结果之前写进 `aggregate_e4.py`）

| 组合 | 情形 | E4-H1 记录 | 论文写法 |
|---|---|---|---|
| Walker2d 安全持平，StackCube 确证，HalfCheetah 触发 F2 | **D** | 通过（由 StackCube 在第 1 步驱动） | 有条件的跨架构泛化：从 IQL 到扩散策略获得确证；Walker2d 与真实 trace 上安全持平；HalfCheetah 界定边界。 |
| Walker2d 安全持平，StackCube 持平或未通过 | **C_complete** | 未获确证 | 按情形 C 写，但 Walker2d 写为“安全持平”，不写“迁移失败”。 |
| Walker2d 安全持平，StackCube 未运行 | **C_incomplete_no_stackcube** | 未获确证（协议未完整执行） | 同上，并注明 StackCube 因数据不可恢复、等价检验未通过而未运行，与“已运行但未通过”分开写。 |

“未获确证”的标准表述采用 Gemini 在分析第 Q2 节给出的版本。

## 3. E6：由代价比确定 α 的跨任务预注册实验

### 3.1 第一阶段：校准（seed 101/102）

- **任务**：Hopper、Walker2d、HalfCheetah，三个任务都重新运行，以保证条件一致。E1 的 Hopper 结果只作描述性对照。
- **场景**：`fixed_delay_2`、`fixed_delay_4`。
- **方法**：`cadr_oracle_age_offset`，偏移取 {−1, 0, +1}，`oracle_age_offset_start="first_arrival"`。
- **规模**：每格 20 回合，共 3 任务 × 2 场景 × 3 偏移 × 2 seed × 20 = 720 回合。
- **截断检查**：必须报告实际平均偏移和截断比例。偏移 ±1 的截断比例应为 0；若不为 0，如实报告，并在公式中按实际平均偏移归一化。
- **公式**（确定性，无可调自由度）：
  - R̄ₛ(δ) 为场景 s、偏移 δ 下，2 个 seed 等权、各 20 回合的平均回报。
  - 每个场景的代价：
    - c_低估⁽ˢ⁾ = max(0, R̄ₛ(0) − R̄ₛ(−1))
    - c_高估⁽ˢ⁾ = max(0, R̄ₛ(0) − R̄ₛ(+1))
  - 对两个场景等权平均，得到 c̄_低估 和 c̄_高估。
  - α̂ = round₀.₀₅(clip₍₀.₁₀, ₀.₉₅₎(c̄_低估 / (c̄_低估 + c̄_高估)))。四舍五入到 0.05 的格点，恰在两格之间时取较大值。分母为 0 时取 0.50。
- **E6-H0（次要，点估计）**：α̂_HalfCheetah < min(α̂_Walker2d, α̂_Hopper)。
- 第一阶段结果单独开 PR，经 Claude 审核后**锁定三个 α̂**，此后不再修改。

### 3.2 第二阶段：留出检验（seed 103/104/105，全新评测种子）

- **评测种子**：所有方法统一使用 `eval_seed + 10_000_000`，每场景 20 回合。
- **场景**：`clean_delay_0`，以及 4 个重点场景：`drifting_to_long_delay`、`markov_switching`、`ood_support_shift`、`ood_changepoint`。
- **任务**：HalfCheetah、Walker2d、Hopper。
- **方法**：
  - `direct`：只跑 `clean_delay_0`，用于门控和计算 M；
  - `in_order_age`
  - `full_hazard(τ=48)`
  - `full_hazard(τ=12)`
  - `upper_quantile(12, 0.90)`
  - `upper_quantile(12, α̂_task)`

  若 α̂_task 恰好等于 0.90，两个 `upper_quantile` 配置完全相同，只跑一次并注明。
- **门控**：`clean_delay_0` 上，`upper_quantile(12, α̂_task)` 必须与 `direct` 逐位一致。
- **无害门槛**：M = max(100, 0.03 × R̄_clean)，R̄_clean 取自新评测种子上 `direct` × `clean_delay_0` 的均值。
- **区间**：均为 95%，且都按 4 个重点场景等权合并计算。

| 假设 | 地位 | 通过条件 |
|---|---|---|
| **E6-H1** HalfCheetah 扭转 | **主假设**（水平 0.05） | ① `uq(α̂_HC) − uq(0.90)` 的区间下界 > 0；**且** ② `uq(α̂_HC) − full_hazard(48)` 的区间上界 ≥ 0 |
| E6-H2 Walker2d | 次要 | `uq(α̂_W) − full_hazard(48)` 的区间下界 > 0；且没有任何场景的 `uq(α̂_W) − in_order` 区间上界 < −M |
| E6-H2b Hopper | 次要 | `uq(α̂_H) − uq(0.90)` 的区间下界 ≥ −M；且没有任何场景的 `uq(α̂_H) − in_order` 区间上界 < −M |

- **描述性结果**：所有方法两两配对的差值；`full_hazard(12)` 相关的对比，用于分离“α 校准”与“动作平均（M1）”各自的贡献；逐场景表。
- 若 α̂_HC = 0.90，E6-H1 第 ① 条自动不通过，必须如实报告，不得改用其他 α。若 α̂_Hopper = 0.90，E6-H2b 的差值为 0，自然满足，注明“公式结果与网格选参值一致”。

### 3.3 结果对论文的影响（预先锁定）

- **E6-H1 通过**：“由代价比确定分位数”升级为方法核心，题目改为突出代价不对称的年龄决策，HalfCheetah 成为理论的正面证据。
- **E6-H1 不通过**：维持第 2 节的写法（C 或 D），E6 作为如实报告的负结果放入讨论部分。

## 4. 预检

两层预检，与 E4 相同：
1. 每个会话开始时，先跑 Hopper P2a 的 20 回合，逐位比对。
2. 每个任务的第一个单元格在同一会话中重复运行前 2 回合，两次逐位比对。

E6 第一阶段和第二阶段都要执行。任一预检失败，立即中止并报告。

## 5. Codex 执行步骤

1. **`codex/E4-stackcube-equivalence`**：实现第 1 节的等价检验脚本，以及第 2 节的 `aggregate_e4.py` 情形映射，附单元测试。经 Claude 审核合并后，运行等价检验，提交报告。
   - 通过：经 Claude 确认后运行 StackCube，约 6.7 T4 小时。
   - 不通过：按 `C_incomplete_no_stackcube` 生成 E4 的最终 `decision.json`。
2. **`codex/E6-impl`**：实现两个阶段的配置生成、α̂ 计算、预检、E6-H0/H1/H2/H2b 判定代码，附测试。经 Claude 审核合并后：
   - 先运行第一阶段（约 2 T4 小时），提交 α̂ 的 PR，由 Claude 锁定；
   - 再运行第二阶段（约 8–9 T4 小时），提交结果 PR。
3. 第 1 步和第 2 步互相独立，可以并行推进。
