# StackCube 补充实验定稿（2026-12-08）

**依据**：Gemini 第 1 轮设计 [gemini_stackcube_v2_design.md](gemini_stackcube_v2_design.md)（#77）。我逐项核对了该设计，并在 Gemini 自己给出的备选项中做了选择（见第 0 节），没有新的分歧，因此直接定稿。

**执行细节**：本文件未写到的部分，以 Gemini 设计文档对应小节为准。

## 0. Claude 核对与选择

**核对结果**
- 以下内容与仓库文件一致：
  - v1 动力学超参：20,000 步、batch 512、5 成员 `[256, 256]`、学习率 3e-4；
  - 候选 A 的数据与元数据 SHA-256；
  - `state_mean` 与 `state_std` 的指纹；
  - 5 个 seed 的划分规模与归档 MSE。
- ~~一处小更正：v1 配置里 `max_episode_steps` 为空~~。**更正（#79 审核）**：这是 Claude 读错了层级。v1 配置的 `environment.max_episode_steps` 为 200，与 Gemini 的说法一致。
- **成员健康检查的分母（#79 审核确认）**：用集成均值预测的全量验证 MSE 作分母，不用成员 MSE 的平均。原因：5 个成员时，最大成员 MSE 不可能超过成员平均的 5 倍，那样的检查永远通过、毫无作用；以均值预测为分母，单个成员发散时才能被检出。1.25× 门槛仍用归档的成员平均 MSE。

**对 Gemini 三个确认点的回答**
1. **重训质量门槛**：同意两层门槛，即硬结构精确匹配，加上单步和 8 步 MSE 不超过归档值 1.25 倍（均值和最差值都要满足）。
2. **留出规模**：同意每个 seed 跑 20 回合。`clean_delay_0` 选择跑**全部 6 个方法**（1,260 回合，约 7.7 小时），与 MuJoCo 的 E6 逐格一致；无害检查也覆盖全部 4 个场景，含 `clean_delay_0`。作者明确表示算力充足。
3. **SC-E6-H1 的定义**：同意。主假设为“门控 + 无害 + 不劣于 0.90 + 优于 full_hazard(24)”；“优于 0.90”作为次要假设 SC-E6-H2。理由：StackCube 主实验尚未运行，不能预设固定的 0.90 在这里表现差。

## 1. 第 1 步：重训 StackCube 动力学模型（`codex/stackcube-v2-retrain`）

- 新增 `retrain_stackcube_dynamics.py`，执行 Gemini 第 1.1 节的 5 道硬校验：
  1. 锁定候选 A；
  2. 断言 v1 配置与归档检查点里保存的配置完全一致；
  3. 调用未改动的 `train_cadr.py --dynamics-only`；
  4. 输出写入 `runs/revision_v2_dp_dynamics_stackcube_seed{seed}/`；
  5. 记录完整的运行环境与指纹。
- 按 Gemini 第 1.2 节报告质量指标，按第 1.3 节自动判定两层门槛。
- 结果 PR 经 Claude 审核后写入审核锁，锁定新检查点的 SHA-256。门槛未通过就中止，不得私自换 seed 或调超参。

## 2. 第 2 步：StackCube 主实验（`codex/stackcube-v2-main`）

- 沿用原 E4 的 StackCube 设定：
  - 5 个场景、5 个方法，每 seed 10 回合，共 1,100 回合；
  - `eval_seed=51000007`；
  - 在 seed 101 上计时；
  - 两层预检：PickCube P2a 硬件门控，加上 StackCube 首格重复门控。
- 使用第 1 步锁定的新动力学模型和原冻结的 DP 检查点。
- 判定沿用 Gemini 第 2.3 节：
  - **SC-H1** 为唯一确证性假设：Rüger 3 取 2，95% 区间，FWER ≤ 0.0375；同时要求 SC-F1、SC-F3 均为假。
  - **SC-H2** 为次要假设。
  - SC-F1 至 SC-F3 定义不变。
  - 结论映射 5 档：`implementation_abort`、`SC_positive_transfer`、`SC_mixed_f2_triggered`、`SC_safe_parity`、`SC_transfer_failure`。
- 结果写入 `results/revision/StackCube_v2/main/`。**已结案的 E4 判定文件与代码不得改动。**

## 3. 第 3 步：DP 偏移功能与 StackCube E6 校准（`codex/stackcube-v2-e6-impl`）

- **DP 偏移功能**：新增隔离的 DP 首包门控逐步偏移控制器，只对 `ablation_v2_e6_calibration_stackcube` 这一 series 开放，偏移只允许取 {−1, 0, 1}。附 Gemini 第 3.4 节列出的 5 类单元测试，其中必须包含“默认 DP 路径逐位不变”和“offset=0 与 `cadr_oracle_age` 逐位等价”两项。
- **校准**：seed 101/102，`fixed_delay_2` 和 `fixed_delay_4`，偏移 {−1, 0, +1}，每 seed 20 回合，共 240 回合，`eval_seed=51000007`。α̂ 的确定性公式与 MuJoCo 的 E6 完全相同，端点为 occupancy（pp）。
- **SC-E6-H0**（方向性预测，现在锁定）：0.40 < α̂_StackCube ≤ 0.75。
- 校准结果 PR 经 Claude 复算后锁定 α̂，并把锁文件的 SHA-256 写进代码。

## 4. 第 4 步：StackCube E6 留出检验（`codex/stackcube-v2-e6-holdout`）

- **规模**：seed 103–105，`eval_seed=61000007`，每 seed 20 回合。
- **场景**：`clean_delay_0`，加 3 个重点场景：`markov_switching`、`ood_changepoint`、`ood_drifting`。
- **方法**：`direct` 只跑 `clean_delay_0`；`in_order_age`、`full_hazard(24)`、`full_hazard(12)`、`upper_quantile(12, 0.90)`、`upper_quantile(12, α̂)` 在 4 个场景上全部运行。共 1,260 回合；若 α̂ = 0.90，则去掉重复的配置。
- **判定**：沿用 Gemini 第 3.3 节的 SC-E6-H1 和 SC-E6-H2，并做一处调整：SC-E6-H1 第 ② 条（无害）的检查范围扩大到全部 4 个场景。

## 5. 顺序与预算

- **顺序**：第 1 步完成后，第 2 步和第 3 步可以并行；第 4 步要等 α̂ 锁定后才能开始。
- **预算**：约 0.6 + 6.7 + 1.5 + 7.7 ≈ **16.5 个 T4 小时**，加上预检。

## 6. 第 1 步结果与锁定（Claude，2026-12-08）

- **重训结果**（#81）：5 个 seed 都跑完了 20,000 步。数据划分规模和归一化指纹与归档完全一致，参数全部有限。成员健康比（最大成员 MSE ÷ 集成均值预测 MSE）最高 1.28，远低于 5 倍上限。
- **1.25× 门槛**：四项全部通过，数值我已复算：
  - 单步 MSE：均值 0.01889（上限 0.02267），最大值 0.03604（上限 0.04320）；
  - 8 步 MSE：均值 0.06219（上限 0.07392），最大值 0.10948（上限 0.13238）。
- **描述性观察**：seed 104 的 8 步误差是归档的 1.44 倍，但预注册门槛看的是 5 个 seed 的均值和最大值。
- **锁定**：`results/revision/StackCube_v2/review_lock.json` 已改为 `reviewed`，审核人为 Claude。锁文件（LF）的 SHA-256 为 **`6ced0f973099ab6fee2d1bd02bb7af9b3ea5007d249f79bbe917abf5ddab1dd7`**。第 2、3、4 步的实现必须把这个值写入代码，并通过 `load_reviewed_checkpoints` 加载新动力学模型。

## 7. 第 2 步主实验与第 3 步校准结果（Claude，2026-12-10）

### 7.1 主实验（#86）：`SC_safe_parity`

1,100 个回合全部完成，预检和无时延逐位门控都通过。

**预注册判定**
- SC-H1：重点场景中只有 `ood_changepoint` 一个显著（+3.99 pp [0.31, 8.59]），没达到 3 个中 2 个的要求，不通过。
- SC-H2：0/3，不通过。
- SC-F1 至 SC-F3 都没有触发。
- 按预先锁定的映射，结论为**安全持平**。

**描述性结果**（3 个重点场景等权合并，单位 pp）

| 对比 | 差值 | 95% 区间 |
|---|---:|---:|
| upper_quantile(0.90) − in_order | +1.81 | [0.19, 3.57] |
| upper_quantile(0.90) − full_hazard(24) | +2.06 | [−2.50, 6.53] |
| oracle − upper_quantile(0.90) | +0.44 | [−2.62, 4.00] |
| 所有 CADR 方法 − direct | 约 +8.5 至 +11 | 均显著 |

- 在 StackCube 上，各 CADR 变体之间的余量很小：oracle 只比 in_order 高 2.25 pp，而 upper_quantile 几乎追平 oracle。所以“哪种年龄规则更好”在这个任务上能拉开的空间有限。
- `clean_delay_0`（21.8 pp）低于部分时延场景下的 CADR（例如 fixed_delay_4 为 27.9 pp）。各场景的回合种子不同，每格只有 5 × 10 个回合，这只是描述性现象，不做解读。

### 7.2 E6 校准（#85）：锁定 α̂_StackCube = 0.50

- 240 个回合，两层预检通过；±1 偏移都按要求生效，截断比例全部为 0。
- 代价（pp）：低估 13.05 / 14.04，高估 11.80 / 14.33；均值为 13.54 和 13.06。比值 0.509，取整后为 **0.50**，我已复算。
- **SC-E6-H0 成立**：0.40 < 0.50 ≤ 0.75。
- StackCube 对年龄误差的两个方向都很敏感。oracle 年龄下的占用率约为 30 pp，偏移 1 步就掉到 16–18 pp，相当于损失近一半。而且两个方向的代价几乎对称，与“既会因为偏新而错过抓取时机，也会因为偏旧而提前松爪”的机理预测一致。
- **锁定**：`review_lock.json` 已改为 `reviewed`，审核人为 Claude。锁文件（LF）的 SHA-256 为 **`2648e77cae73bb7f2cbf107e7e8b00e3855a6d278a0754f6935d3d8d89602600`**，已写入 `stackcube_v2_e6_holdout.py` 的 `CALIBRATION_LOCK_SHA256`。
- 下一步：Codex 生成并运行第 4 步留出检验，共 1,260 回合。
