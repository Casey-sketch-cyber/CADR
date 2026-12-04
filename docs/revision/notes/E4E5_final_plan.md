# E4/E5 定稿方案：跨任务与真实网络验证（Claude 与 Gemini 两轮讨论后一致，2026-12-04）

讨论过程见 [e4e5_discussion.md](e4e5_discussion.md)，相关 PR 为 #51、#52、#53。我核对过 Gemini 第 2 轮给出的 Hopper 参照值：E3 留出 seed 上，4 个重点场景的均值为 262.1，无时延回报为 3387.1，相对增益 7.74%。

## 0. 通用规则

- **零重调参**：一律使用 E2 锁定的 `upper_quantile(τ=12, α=0.90)`，不在任何新任务或 trace 上重新选参。旧基线 `full_hazard` 使用各任务 v1 配置自身的 τ：MuJoCo 和真实 trace 为 48，StackCube 为 24。
- **seed 与硬件**：训练 seed 101–105 全部使用，只在 Colab Tesla T4 上运行。不提交原始轨迹、checkpoint 或数据。
- **统计方法**：区间统一使用 P2a 的配对层次 bootstrap，先抽 seed、再抽回合，10,000 次重采样，随机种子 20261124。
- **执行顺序**：先交实现 PR，经 Claude 审核合并后再正式运行，结果单独开 PR。

## 1. 任务、场景与方法

| 模块 | 任务 / 策略 | 场景 | 回合 / seed | 方法 |
|---|---|---|---:|---|
| E4-主 1 | Walker2d / IQL | 8 个：`clean_delay_0`、`fixed_delay_8`、`iid_in_support`、`markov_switching`、`changepoint_in_support`、`drifting_to_long_delay`、`ood_support_shift`、`ood_changepoint` | 20 | 5 个（见下） |
| E4-边界 | HalfCheetah / IQL | 5 个：`clean_delay_0`，加 4 个重点场景（`drifting_to_long_delay`、`markov_switching`、`ood_support_shift`、`ood_changepoint`） | 20 | 5 个 |
| E4-主 2 | StackCube / DP（`act_horizon=8`） | 5 个：`clean_delay_0`（只跑 `direct` 和 `upper_quantile`，用于门控）、`fixed_delay_4`、`markov_switching`、`ood_changepoint`、`ood_drifting` | 10 | 5 个 |
| E5 | Hopper / IQL，真实 trace | 10 个：5 条 trace（3 条 5G、2 条 WiFi）×（`native`、`x4`） | 20 | 4 个（不跑 oracle） |

**5 个方法**：`direct`、`full_hazard(legacy τ)`、`in_order_age`、`upper_quantile(12, 0.90)`、`cadr_oracle_age`。

**重点场景**（用于 Rüger 判定）：
- Walker2d 和 HalfCheetah：`drifting_to_long_delay`、`markov_switching`、`ood_support_shift`、`ood_changepoint`
- StackCube：`markov_switching`、`ood_changepoint`、`ood_drifting`

**StackCube 端点（开跑前锁定）**：
- 主端点：`mean_success_occupancy`，单位为百分点（pp）。
- 次端点：`success_at_end_rate`、`success_once_rate`；`ood_changepoint` 另外报告 `mean_post_change_success_occupancy`。

PickCube 只引用 P2a 的结果，用来说明它已经饱和。Adroit 和 PegInsertion 不纳入。

## 2. 预检（两层）

1. **硬件与软件层**：每个 IQL 会话开始时，先跑 Hopper seed 103 × `fixed_delay_8` × `in_order_age` 的 20 回合，必须与 P2a 逐位一致。
   - ManiSkill 会话（`envs/maniskill-dp`）改用 P2a 已归档的 PickCube seed 101 × `fixed_delay_8` × `in_order_age` 的前 2 回合，与归档逐位比对。
2. **任务层**：每个新任务的第一个单元格（seed 101 × 第一个时延场景 × `in_order_age`）在同一会话中重复运行前 2 回合。以下内容必须两次逐位一致：
   - 回合种子
   - 回合长度
   - 回报
   - ManiSkill 的逐步成功数组

任一预检失败都立即中止并报告，不得修改代码或配置。

## 3. 预注册判定

**无害门槛 M**：
- MuJoCo 任务：M = max(100, 0.03 × R̄_clean)。R̄_clean 是该任务 5 个 seed 上 `clean_delay_0` × `direct` 的平均回报。
- StackCube 主端点：M = 3.0 pp。

**每个任务的迁移失败条件**：满足下列任一条，即判定该任务迁移失败。
- **F1**：任一场景中，`upper_quantile − in_order_age` 的 95% 区间上界 < −M。
- **F2**：在重点场景的等权均值上，`upper_quantile − full_hazard(legacy τ)` 的 95% 区间上界 < 0。
- **F3**：`clean_delay_0` 上 `upper_quantile` 与 `direct` 不逐位一致。这属于实现故障，立即中止。

### E4-H1（唯一确证性假设，强意义 FWER ≤ 0.05）

对比对象为 `upper_quantile − in_order_age`。

1. **无害门控**：Walker2d 的 8 个场景和 StackCube 的 5 个场景，都没有区间上界 < −M 的场景，并且两个任务的 `clean_delay_0` 都逐位一致。
2. **Holm–Rüger 第 1 步**（双侧 97.5% 区间）：
   - Walker2d：4 个重点场景中至少 2 个的区间下界 > 0；
   - StackCube：3 个重点场景中至少 2 个的区间下界 > 0；
   - 至少一个任务通过，第 1 步才算通过。
3. **Holm–Rüger 第 2 步**（双侧 95% 区间）：用同样的条件检验第 1 步没有通过的那个任务。

**结论分层**：两个任务都通过 → 跨任务、跨架构双重确证；只有一个通过 → 该任务确证，另一个按 F1/F2 判断是“安全持平”还是“迁移失败”；都不通过 → 按第 4 节的情形 C 写。

### E4-H2（次要假设，每个任务单独检验，水平 0.05）

对比对象为 `upper_quantile − full_hazard(legacy τ)`。
- Walker2d：4 个重点场景中至少 3 个的 95% 区间下界 > 0。
- StackCube：3 个重点场景中至少 2 个的 95% 区间下界 > 0。

### E4-H3（HalfCheetah 机制边界，次要假设）

1. **安全性**：没有场景的 `upper_quantile − in_order_age` 区间上界 < −M；并且 4 个重点场景中至少 3 个的 `upper_quantile − direct` 区间下界 > 0。
2. **方向性预测（点估计，开跑前写定）**：把 4 个重点场景上 `upper_quantile − in_order_age` 的等权均值除以 R̄_clean，作为相对增益。预测 HalfCheetah 的相对增益小于 Hopper（E3 留出 seed：7.74%）与 Walker2d 两者中较小的那个。原始回报口径同时报告。无论预测是否成立，都如实报告。
3. **描述性结果**：报告 4 个重点场景上 `upper_quantile − in_order_age`、`in_order_age − full_hazard(48)`、`cadr_oracle_age − in_order_age` 三个差值。

### E5（独立外推检验，水平 0.05）

以 5 条 trace 的等权均值作为指标，分 `native` 和 `x4` 两档。以下三条都满足，才算 E5 通过；每条各自报告：
1. 两档的 `upper_quantile − direct` 区间下界都 > 0。
2. 10 个 trace × 缩放组合中，没有任何一个 `upper_quantile − in_order_age` 的区间上界 < −100。
3. `x4` 档的 `upper_quantile − full_hazard(48)` 区间下界 > 0。

另外逐 trace 报告各方法的差值和区间。

## 4. 结果的写法（预先锁定）

- **情形 A**：Walker2d 正向迁移；StackCube 正向迁移或安全持平；HalfCheetah 安全持平或增益较小。写法：零重调参的跨任务泛化成立，HalfCheetah 作为机制边界的证据。
- **情形 B**：Walker2d 正向迁移，但 HalfCheetah 迁移失败。写法：不重调参数，如实报告；把 α=0.90 的适用范围界定为“有失稳或终止风险的控制任务”，把自适应估计代价比列为未来工作。
- **情形 C**：Walker2d 迁移失败。写法：不再声称通用迁移，主线收缩为 Hopper 上已确证的机制剖析和分位数决策族。任何事后探索都必须经作者与 Claude 批准，并标注为探索性分析。

## 5. Codex 执行步骤

1. **E4 实现 PR**（分支 `codex/E4-impl`）：
   - 编写 Walker2d、HalfCheetah、StackCube 的 prepare、run、aggregate 脚本；
   - 实现两层预检；
   - 把 E4-H1、E4-H2、E4-H3（含方向性预测）和 F1–F3 写成代码，并附单元测试；
   - 在 Walker2d seed 101 和 StackCube seed 101 上开启 `measure_controller_timing`，只作描述性报告。
2. **E5 实现 PR**（分支 `codex/E5-impl`）：
   - 编写 Hopper 真实 trace 的 prepare、run、aggregate 脚本，并把 E5 判定写成代码；
   - 作者把 5 条 trace CSV 上传到 Colab 后，用 CPU 生成 trace 分布审计表，随 PR 提交，**先审再跑**。审计表逐条报告 `native` 和 `x4` 下的时延 p50、p95、p99 和最大值，以及以下比例：时延为 0、时延达到上限 32（区分截断造成和推断中断造成）、乱序到达。
3. 两个实现 PR 都合并后再正式运行。可以在 IQL 会话和 ManiSkill 会话中分别运行，结果按模块分别开 PR。
4. **预算**：保守上界约 19.9 个 T4 小时，预计实际 16.5–18.5 小时。之后如有余量，按优先级依次补跑：Hopper trace 的 `x2` 档；Walker2d 的真实 trace。补跑前需另行批准。
