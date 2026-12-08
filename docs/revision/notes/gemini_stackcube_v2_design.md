# StackCube 补充实验设计（Gemini 第 1 轮，2026-12-08）

依据任务书 [GEMINI_STACKCUBE_V2_BRIEF.md](../GEMINI_STACKCUBE_V2_BRIEF.md)，本文就作者决定的 StackCube 两阶段补充实验（① 动力学模型 5-seed 重训与 E4 标准独立主实验；② StackCube 上的 E6 代价比定 $\alpha$ 校准与留出实验）逐条回答 Q1–Q3、Q5（Q4 论文写法按更新后的任务书本轮不讨论），并在文末给出可直接交给 Codex 执行的**建议方案**。

**本方案严格遵守的锁定边界**（不修改、不重开）：
- 其余所有任务（Hopper、Walker2d、HalfCheetah、PickCube）及真实网络 trace（E5）的数据、模型与已结案结论一律不动；原 `E4-H1`（`results/revision/E4/decision.json` 中的 `C_incomplete_no_stackcube` / `incomplete_not_confirmed`）保持结案状态，不作改写。
- 扩散策略（DP）继续使用原冻结检查点（`runs/formal_v1_dp_stackcube_seed{101..105}/checkpoints/best_eval_success_once.pt`，见 `scripts/revision/prepare_e4.py:71`），不重训策略。
- 锁定参数保持不变：$\tau = 12$，固定 $\alpha = 0.90$；StackCube 旧基线 `full_hazard` 使用 v1 自身的 $\tau = 24$（`configs/generated_formal_v1_stackcube_synthetic_seed101.json:38`）；主端点为 `mean_success_occupancy`（百分点 pp）；无害门槛 $M = 3.0\text{ pp}$；StackCube 主实验的场景、5 个方法与每 seed 10 回合设置完全沿用 [E4E5_final_plan.md](E4E5_final_plan.md) 第 1 节。
- 所有区间统一沿用 P2a 的配对层次 bootstrap：先抽 seed、再抽回合，10,000 次重采样，随机种子 `20261124`（`E4E5_final_plan.md:9`、`E6_final_plan.md:9`）。
- 只在 Colab Tesla T4 上运行；不修改任何 v1 配置文件；不提交原始轨迹、检查点或数据。

---

## Q1：重训动力学模型

### 1.1 如何保证严格沿用原 v1 训练配置

仓库内 5 份原始配置文件 `configs/generated_formal_v1_stackcube_synthetic_seed10{1..5}.json` 均完整保留且彼此仅在 `seed` 字段不同。其动力学训练关键超参核对如下（见 `configs/generated_formal_v1_stackcube_synthetic_seed101.json:11-41`）：

| 参数 | v1 配置值 | 来源 |
|---|---|---|
| `seed` | `101, 102, 103, 104, 105` | `configs/generated_formal_v1_stackcube_synthetic_seed10{1..5}.json` |
| `dataset_id` | `maniskill/StackCube-v1/motionplanning_state_official_dp_v3_0_1` | 同上第 8 行 |
| `dataset_path` | `data/maniskill/processed/StackCube-v1/motionplanning_state_official_dp_v3_0_1/trajectory.state.pd_ee_delta_pos.physx_cpu.h5` | 同上第 9 行 |
| `dynamics_hidden_dims` | `[256, 256]` | 同上第 13–16 行 |
| `ensemble_size` | `5` | 同上第 19 行 |
| `dynamics_batch_size` | `512` | 同上第 12 行 |
| `dynamics_learning_rate` | `0.0003` | 同上第 17 行 |
| `dynamics_training_steps` | `20000` | 同上第 18 行 |
| `max_delay`（多步验证 rollout 上限） | `8` | 同上第 35 行 |
| `device` | `"cuda"` | 同上第 11 行 |
| 划分规则 | 整回合随机 90/10 划分，划分种子 `seed + 303` | `src/dt_corl_delay/train_cadr.py` 与 `results/revision/E4/stackcube_equivalence.json:76` |

为确保“零漂移”复现原训练逻辑，建议通过新增独立包装脚本 `scripts/revision/retrain_stackcube_dynamics.py` 强制执行以下 5 道硬校验：
1. **数据文件与元数据 SHA-256 锁定**：训练前强制核对本地 `.h5` 文件与 `results/revision/E4/stackcube_equivalence.json:2-6` 中已验证逐字节可复现的候选 A 完全一致（`.h5` SHA-256 = `9f617dc3b3f2b6759231deea00f1e8aa5fb0a559e6ec425ee88ec42491aae3f9`，`55,903,369` 字节；元数据 `.json` SHA-256 = `6a0eab8e732de0033e9f67fbcf3595bb3254fba3416a005a67cba556519325ca`）。
2. **配置文件与归档检查点 `payload["config"]` 双重交叉校验**：直接读取不可变的 `configs/generated_formal_v1_stackcube_synthetic_seed{seed}.json`（严禁改写原配置），并在训练启动前读取对应 v1 归档动力学检查点 `runs/formal_v1_dp_dynamics_stackcube_seed{seed}/dynamics_checkpoint.pt` 中的 `payload["config"]`，逐项断言上述所有动力学训练键完全一致；如有任一字段不一致，立即中止并报错。
3. **沿用原入口 `--dynamics-only` 且输出完全隔离**：直接调用未改动的 `train_cadr.py` 动力学训练路径（`--dynamics-only`），输出写入新目录 `runs/revision_v2_dp_dynamics_stackcube_seed{seed}/`，绝不覆盖 `runs/formal_v1_dp_dynamics_stackcube_seed{seed}/`。
4. **记录完整运行环境与指纹**：在产出摘要 `results/revision/StackCube_v2/retrain_summary.json` 中记录 `git_commit`、PyTorch/CUDA/GPU 型号、数据 `.h5` 与 `.json` SHA-256、新 `dynamics_checkpoint.pt` SHA-256、`state_mean_sha256`、`state_std_sha256`、`episode_split` 整数明细与每 seed 墙钟耗时。
5. **与评测计划强绑定**：后续 StackCube 主实验与 E6 脚本必须通过 `retrain_summary.json` 的审核锁（类似 E6 的 `review_lock.json`）读取新动力学检查点路径与 SHA-256，杜绝误加载旧 v1 动力学模型。

### 1.2 训练后必须报告的质量指标

由 `results/revision/E4/stackcube_equivalence.json:65-294` 可知，v1 归档 5 个 seed 的动力学验证指标如下（均已在仓库中归档）：

| Seed | 归档训练/验证回合数 | 归档训练/验证转移数 | 归档单步验证 MSE | 归档 8 步多步验证 MSE |
|---:|---|---:|---:|---:|
| 101 | 891 / 99 | 96,591 / 10,829 | `0.018066` | `0.044962` |
| 102 | 891 / 99 | 96,874 / 10,546 | `0.032366` | `0.105901` |
| 103 | 891 / 99 | 96,001 / 11,419 | `0.034563` | `0.092857` |
| 104 | 891 / 99 | 96,726 / 10,694 | `0.003489` | `0.022693` |
| 105 | 891 / 99 | 96,714 / 10,706 | `0.002201` | `0.029265` |
| **5-seed 均值** | **891 / 99** | **96,581.2 / 10,838.8** | **`0.018137`** | **`0.059135`** |
| **5-seed 最差值** | — | — | **`0.034563`** | **`0.105901`** |

重训完成后，建议在 `results/revision/StackCube_v2/retrain_report.md` 与 `retrain_summary.json` 中逐 seed 及汇总报告：
1. **划分与归一化指纹**：`training_episodes`、`validation_episodes`、`training_transitions`、`validation_transitions`，以及 `state_mean_sha256`、`state_std_sha256`（应与候选 A 检验值 `414b47e8aed2da19edc0a33045c8b096d1d3fdd677661287b8b6dcdb82e7ce5d` 和 `db65013a68316cc3e19b4465dabc3fb6d97239f8979e0f85ef8c82bdda3abce4` 完全一致，见 `stackcube_equivalence.json:93-96`）。
2. **单步与多步验证误差**：`validation_mse`（单步标准化空间 MSE）与 `validation_multistep_mse`（8 步自回归 rollout MSE，`multistep_rollout_horizon = 8`），并列出与上表 v1 归档值的描述性比值（`new / archived`）。
3. **训练收敛与集成健康度**：20,000 步最终训练损失、5 个 ensemble 成员各自的单步验证 MSE（范围与标准差）、成员预测离散度（确认 5 成员未发生坍缩或个别成员发散）、全参数有限性检查（无 `NaN`/`Inf`）。

### 1.3 训练质量门槛（建议设立，且采用两层门槛）

**应当设立训练质量门槛，不达标即中止并交 Claude 与作者审查（严禁私自换 seed 或调超参重跑）**。

但设置门槛时必须注意上表揭示的一个关键统计事实：v1 归档单步验证 MSE 在 5 个 seed 之间跨越了 **15.7 倍**（`0.002201` 至 `0.034563`），原因很可能是 `seed + 303` 随机抽入验证集的 99 条轨迹中包含少量高误差轨迹。因此**不宜**设极窄的“逐 seed 相对差 ≤ 5%”门槛（那会把正常的随机初始化/硬件浮点差异误判为失败），而应设为**硬结构门槛 + 1.25× 误差上限门槛**：

1. **硬结构门槛（必须 100% 精确满足）**：
   - 5 个 seed 的 `episode_split`（训练/验证回合数与转移数）与上表归档整数值**逐一完全相等**；
   - `state_mean_sha256` 与 `state_std_sha256` 与候选 A 逐位一致；
   - `state_dim == 48`、`action_dim == 4`，全部 20,000 步完成，所有权重与验证指标有限（无 `NaN`/`Inf`），且 5 个 ensemble 成员单步 MSE 均在正常量级（无单成员发散，单成员 MSE ≤ 集成单步 MSE 的 5 倍）。
2. **定量质量门槛（基于 v1 归档基线的 1.25× 宽松防退化红线）**：
   - **单步验证 MSE**：5-seed 均值 $\le 1.25 \times 0.018137 = 0.02267$，且最差单 seed $\le 1.25 \times 0.034563 = 0.04320$；
   - **8 步多步验证 MSE**：5-seed 均值 $\le 1.25 \times 0.059135 = 0.07392$，且最差单 seed $\le 1.25 \times 0.105901 = 0.13238$。

**理由**：候选 A 上旧权重重算的 5-seed 均值单步 MSE 为 `0.01883`（仅比归档高 3.8%），8 步 MSE 为 `0.05919`（与归档几乎持平）。在同源新数据上配对重训后，预期新模型单步与 8 步 MSE 应与归档持平甚至略低；`1.25×` 红线足以容忍 T4 与原训练卡之间的随机初始化/cuBLAS 数值波动，同时能可靠拦截数据归一化错误、训练崩塌或维度错配等实质故障。若任一门槛未通过，立即中止并开 PR 报告，不得进入评测阶段。

---

## Q2：StackCube 主实验（沿用 E4 标准、单独判定）

### 2.1 与原 `E4-H1` 的边界及是否需要 Holm 校正

- 原 `E4-H1`（Walker2d 与 StackCube 联合检验）已按 [E6_final_plan.md](E6_final_plan.md) 第 2 节正式结案为 `C_incomplete_no_stackcube` / `incomplete_not_confirmed`（`results/revision/E4/decision.json` 与 `E6_holdout_review.md:6`），**绝不修改或覆写该记录**。
- 本次 StackCube 主实验作为**独立的跨架构（Diffusion Policy）补充确证研究**进行预注册与独立判定，结果输出到独立目录（如 `results/revision/StackCube_v2/main/`）。
- **不需要 Holm 校正**：原 `E4-H1` 中的 Holm 步骤（先用双侧 97.5% 区间，再对另一任务用双侧 95% 区间，见 `E4E5_final_plan.md:61-65`）是为了控制 **2 个任务**（Walker2d 与 StackCube）之间的族错误率（FWER）。当前独立研究仅含 **1 个任务**（$m = 1$），任务层面的多重性不存在；而单任务内部 **3 个重点场景**（`markov_switching`、`ood_changepoint`、`ood_drifting`）之间的多重性，直接由 **Rüger 3 取 2 规则** 控制：
  - 若每个重点场景按双侧 95% bootstrap 区间检验下界 $> 0$（等价于单侧 $\alpha_{\text{single}} = 0.025$），要求 3 个场景中至少 2 个通过，则由 Rüger（1978）不等式，全局零假设下的单侧 FWER 严格受控于：
    $$\text{FWER} \le \frac{m}{k}\,\alpha_{\text{single}} = \frac{3}{2} \times 0.025 = 0.0375 < 0.05$$
  - 无需额外 Holm 缩窄即可在水平 0.05 下强控 FWER。

### 2.2 锁定的实验配置（逐项沿用 `E4E5_final_plan.md` 与 `prepare_e4.py`）

- **训练 seed**：`101, 102, 103, 104, 105`（5 个重训动力学检查点 + 5 个原冻结 DP 检查点）。
- **评测种子与回合数**：沿用 v1 模板 `eval_seed = 51000007`（`configs/generated_formal_v1_stackcube_synthetic_seed101.json:31`），每 seed 每场景 **10 回合**（`E4E5_final_plan.md:18`、`prepare_e4.py:37-38`）。
- **场景与方法（共 1,100 回合）**：
  - `clean_delay_0`：仅 `direct`、`upper_quantile(12, 0.90)`（$5 \times 10 \times 2 = 100$ 回合，用于逐位门控）；
  - 4 个时延场景：`fixed_delay_4`、`markov_switching`、`ood_changepoint`、`ood_drifting`，跑齐 5 个方法：`direct`、`full_hazard(24)`、`in_order_age`、`upper_quantile(12, 0.90)`、`cadr_oracle_age`（$5 \times 10 \times 4 \times 5 = 1,000$ 回合）。
  - 在 `seed 101` 上开启 `measure_controller_timing`（只作描述性报告，同 `E4E5_final_plan.md:102`）。
- **重点场景**（用于 Rüger 3 取 2 判定）：`markov_switching`、`ood_changepoint`、`ood_drifting`（`prepare_e4.py:26`）。
- **端点与门槛**：主端点 `mean_success_occupancy`（pp）；次端点 `success_at_end_rate`、`success_once_rate`（及 `ood_changepoint` 上的 `mean_post_change_success_occupancy`）；无害门槛 $M = 3.0\text{ pp}$。

### 2.3 StackCube 主实验独立预注册判定准则

**失败与门控条件（`SC-F1`–`SC-F3`，沿用 `E4E5_final_plan.md:51-54`）**：
- **`SC-F1`（无害失败）**：全部 5 个场景中，存在任一场景满足 `upper_quantile(12, 0.90) − in_order_age` 的双侧 95% 区间上界 $< -3.0\text{ pp}$。
- **`SC-F2`（旧基线退化）**：3 个重点场景等权均值上，`upper_quantile(12, 0.90) − full_hazard(24)` 的双侧 95% 区间上界 $< 0$。
- **`SC-F3`（实现门控失败）**：`clean_delay_0` 上 `upper_quantile(12, 0.90)` 与 `direct` 不逐位一致（含回合种子、回合长度、回报、逐步成功数组）。属于实现故障，立即中止并排查。

**预注册假设**：

| 假设 | 地位与检验水平 | 对比对象 | 通过条件（全部在主端点 `mean_success_occupancy` 上判定） |
|---|---|---|---|
| **`SC-H1`** | **唯一确证性主假设**（强意义 FWER $\le 0.0375 < 0.05$） | `upper_quantile(12, 0.90) − in_order_age` | ① `SC-F1 = False` 且 `SC-F3 = False`（无害且无时延逐位一致）；**且** ② 3 个重点场景中**至少 2 个**的双侧 95% 区间下界 $> 0$（Rüger 3 取 2）。 |
| **`SC-H2`** | 次要假设（名义水平 0.05） | `upper_quantile(12, 0.90) − full_hazard(24)` | ① `SC-F3 = False`；**且** ② 3 个重点场景中**至少 2 个**的双侧 95% 区间下界 $> 0$（沿用 `E4E5_final_plan.md:73`）。 |

**结论映射（开跑前锁定）**：
- `SC-F3 = True` → `implementation_abort`（立即中止）。
- `SC-H1` 通过且 `SC-F2 = False` → **`SC_positive_transfer`**（零重调参跨架构正向迁移确证；`SC-H2` 同步报告是否优于旧平均法 `τ=24`）。
- `SC-H1` 通过但 `SC-F2 = True` → **`SC_mixed_f2_triggered`**（相对 `in_order` 有效但整体落后旧平均法，如实报告，作为固定 $\alpha = 0.90$ 在 DP 上过保守的动机，交由 E6 检验）。
- `SC-H1` 未通过，且 `SC-F1 = False` 且 `SC-F2 = False` → **`SC_safe_parity`**（安全持平：固定 $\alpha=0.90$ 不伤害性能，但未显著超越 `in_order`）。
- `SC-H1` 未通过，且（`SC-F1 = True` 或 `SC-F2 = True`）→ **`SC_transfer_failure`**（固定 $\alpha=0.90$ 迁移失败，如实报告）。

同时输出全部 5 方法两两配对差值（含 `cadr_oracle_age − upper_quantile`、`in_order_age − full_hazard(24)` 与 `upper_quantile − direct`）及全部次端点表作为描述性结果。

---

## Q3：StackCube 的 E6（代价比定 $\alpha$）

### 3.1 校准阶段（seed 101/102）

#### 1. 选哪两个固定时延场景？

**建议选用 `fixed_delay_2` 与 `fixed_delay_4`**，与 MuJoCo E6（`E6_final_plan.md:47`、`prepare_e6.py:26`）完全一致。逐项排除其余两个可用场景的理由如下：
- **排除 `fixed_delay_8`**：StackCube 的 `max_delay = 8`（`configs/generated_formal_v1_stackcube_synthetic_seed101.json:35`）。偏移公式为 $\text{clip}(a_{\text{true}} + \delta,\; 0,\; \min(t, d_{\max}))$（`src/dt_corl_delay/oracle_age_eval.py:117`）。在 `fixed_delay_8` 下，首包到达后的真实年龄恒为 $8$，施加 $\delta = +1$ 会被 `max_delay = 8` **100% 截断回 8**，导致 `effective_offset = 0`，完全无法测量高估代价 $c_{\text{高估}}$！
- **排除 `fixed_delay_1`**：当真实年龄为 $1$ 时，施加 $\delta = -1$ 会使选定年龄变为 $0$，触发 `CadrDiffusionPolicyController.act()` 中的精确当前观测快捷分支 `exact_current_observation = True`（`src/dt_corl_delay/maniskill_diffusion.py:365-373`，完全跳过动力学 rollout，直接返回 `raw_observation.copy()`）。这会把“是否启用动力学展开”的 0/1 离散边界效应混入单步年龄误差代价中，使 $-1$ 与 $+1$ 处在不对称的误差机制下。
- **选择 `fixed_delay_2` 与 `fixed_delay_4`**：两者均严格位于支撑 $[0, 8]$ 内部（$2 \pm 1 \in \{1, 3\} \subset [1, 8]$，$4 \pm 1 \in \{3, 5\} \subset [1, 8]$），首包到达后的**理论截断比例恒为 0%**，两侧偏移都经过完整的动力学 rollout，且与 MuJoCo 三个任务的 E6 校准场景保持 100% 协议对称。

#### 2. 动作块 `act_horizon=8` 下，年龄偏移应作用在“每一步”还是“仅在重规划步”？

**明确建议：作用在首包到达后的每一步（per-step，与 IQL 路径完全一致），而不是仅作用在重规划那一刻。** 理由完全基于 `src/dt_corl_delay/maniskill_diffusion.py` 的实际代码机制：

1. **`obs_horizon = 2` 的历史帧一致性要求（核心技术原因）**：`CadrDiffusionPolicyController` 维护长度为 `obs_horizon = 2` 的重建观测队列 `self._state_history`（`maniskill_diffusion.py:304, 418-421`），每一步 `act()` 都会执行年龄决策与动力学重构，并将 `reconstructed_raw` 追加进 `self._state_history`。当 `not self._action_queue` 触发重规划时（`maniskill_diffusion.py:423-434`），DP 接收的是最近连续两步的重建观测序列 `[reconstructed_{t-1}, reconstructed_t]`。
   - **如果只在重规划步 $t$ 施加偏移 $\delta$**，那么帧 $t-1$ 使用的是无偏移年龄 $a_{t-1}$，帧 $t$ 使用的是偏移后年龄 $a_t + \delta$，等于人为向 DP 输入了一个**现实中绝对不会出现的 `(0, δ)` 帧间速度/位移跳变伪影**！这测到的不是“年龄系统性偏新/偏旧 1 步的代价”，而是“两帧观测时间基准撕裂的伪影代价”。
   - **如果在首包到达后的每一步都施加偏移 $\delta$**，考察首包到达与重规划时刻的对齐关系：`decision_step = 0` 时队列为空，DP 使用初始观测 `[s_0, s_0]` 立即完成第 1 次重规划（此时首包尚未到达，`first_arrival` 门控关闭，`-1/0/+1` 三条臂完全一致）；`fixed_delay_2` 首包在 `step = 2` 到达，`fixed_delay_4` 首包在 `step = 4` 到达；随后的所有重规划均发生在 `step = 8, 16, 24, ..., 192`（每 8 步一次）。在所有这些重规划时刻 $t \ge 8$，帧 $t-1 \ge 7$ 与帧 $t \ge 8$ 均已远晚于首包到达时刻，因此送入 DP 的连续两帧 `[reconstructed_{t-1}, reconstructed_t]` **同时且一致地携带相同的年龄偏移 $\delta$**，截断比例严格为 0%，忠实反映真实部署中持续高估或低估 1 步时的行为。
2. **与真实分位数控制器执行流完全同构**：在真实评测中，`upper_quantile` 同样是在 `act()` 的**每一步**做年龄决策与状态重建并写入 `_state_history`（`maniskill_diffusion.py:355-421`），而非只在重规划步运行。校准干预与目标控制器的作用时机必须一致。
3. **无缝兼容评估器不变量**：`src/dt_corl_delay/delayed_eval.py:363-367` 强制断言 `decision_steps + gated_off_steps == episode_length`。每步作用天然满足该不变量，无需为 DP 分叉出另一套脆弱的计数逻辑。

#### 3. 校准回合数与确定性公式

- **规模**：seed `101, 102` × 2 场景（`fixed_delay_2`、`fixed_delay_4`）× 3 偏移（`−1, 0, +1`）× **20 回合/seed** = **240 回合**（约 **1.5 个 T4 小时**，见 Q5；`eval_seed = 51000007` 沿用 v1 配置，与 MuJoCo E6 校准不平移 seed 的做法一致，见 `prepare_e6.py:94-102`）。选用 20 回合（而非 10 回合）是因为校准只涉及 2 个 seed，20 回合与 StackCube v1 原始 `eval_episodes = 20` 及 MuJoCo E6 校准保持一致，能显著降低 `c_低估` 与 `c_高估` 的蒙特卡洛噪声，且仅需 1.5 小时。
- **公式（与 `E6_final_plan.md` §3.1 逐字同构，无可调自由度）**：
  - 记 $\bar{O}_s(\delta)$ 为场景 $s \in \{\text{fixed\_delay\_2}, \text{fixed\_delay\_4}\}$、偏移 $\delta \in \{-1, 0, +1\}$ 下，seed 101 与 102 等权、各 20 回合的平均 `mean_success_occupancy`（单位 pp）。
  - 截断检查：报告实际平均偏移与截断比例；若任一偏移截断比例 $> 0$，则如实报告并按实际平均偏移绝对值归一化（`E6_final_plan.md:50`）。理论截断比例为 0，此时直接计算：
    $$c_{\text{低估}}^{(s)} = \max\!\bigl(0,\; \bar{O}_s(0) - \bar{O}_s(-1)\bigr), \qquad c_{\text{高估}}^{(s)} = \max\!\bigl(0,\; \bar{O}_s(0) - \bar{O}_s(+1)\bigr)$$
  - 两场景等权平均得 $\bar{c}_{\text{低估}}$ 与 $\bar{c}_{\text{高估}}$：
    $$\hat{\alpha}_{\text{StackCube}} = \operatorname{round}_{0.05}\!\left(\operatorname{clip}_{[0.10,\,0.95]}\!\left(\frac{\bar{c}_{\text{低估}}}{\bar{c}_{\text{低估}} + \bar{c}_{\text{高估}}}\right)\right)$$
    四舍五入至 `0.05` 格点，恰在两格中点时向上取较大值；若 $\bar{c}_{\text{低估}} + \bar{c}_{\text{高估}} = 0$ 则取 `0.50`。
  - 第一阶段校准结果单独开 PR，由 Claude 核验复算并写入 SHA-256 锁文件锁定 $\hat{\alpha}_{\text{StackCube}}$，之后不得再更改。

---

### 3.2 方向性预测（开跑前锁定：`SC-E6-H0`）

已知 MuJoCo 三个任务的校准锁定值（`docs/revision/notes/E6_calibration_review.md:14-18`）：
- **HalfCheetah**：`c_低估 = 282.5`，`c_高估 = 385.4`，比值 `0.423` → **$\hat{\alpha} = 0.40$**
- **Walker2d**：`c_低估 = 3423.5`，`c_高估 = 1903.8`，比值 `0.643` → **$\hat{\alpha} = 0.65$**
- **Hopper**：`c_低估 = 2323.7`，`c_高估 = 820.5`，比值 `0.739` → **$\hat{\alpha} = 0.75$**

**开跑前预注册预测（`SC-E6-H0`，次要、点估计）**：
> 预测 $\hat{\alpha}_{\text{StackCube}}$ 落在 HalfCheetah（`0.40`）与 Hopper（`0.75`）之间，具体区间满足：
> $$0.40 < \hat{\alpha}_{\text{StackCube}} \le 0.75$$
> （更细的预期落点为 `[0.50, 0.70]`，点估计预期约 `0.55–0.65` `[推测]`。）

**机理理由**：
1. **为何高于 HalfCheetah（`0.40`）**：HalfCheetah 是无终止、高速前冲任务，速度方向稳定，1 步观测滞后（`-1` 偏移）几乎不会破坏姿态，反而 `+1` 过展开引入的动力学模型外推误差更大（`c_高估 > c_低估`）。而 StackCube（`pd_ee_delta_pos` 末端增量位控，200 步稀疏成功占用率）包含抓取对准、闭爪夹取、抬升对位、松爪放置等强接触相位切换：若低估年龄（`-1` 偏移，误以为观测更新），控制器看到的末端位置滞后于真实位姿，在夹取或放置瞬间容易产生位置过冲、撞飞方块或夹空，一旦推倒方块就会丧失大段后续步数的成功占用率。因此其相对低估代价应高于 HalfCheetah。
2. **为何不高于 Hopper（`0.75`）**：Hopper 存在极陡峭的**瞬间不可逆摔倒终止悬崖**（单步相位错误直接提前截断整个 1000 步回合，使 `c_低估 / c_高估 = 2.83`）。StackCube 不会因单步失误提前终止回合（固定 200 步 horizon），而且在 `act_horizon = 8` 开环动作块与低速准静态控制下，**高估年龄（`+1` 偏移）同样有显著接触代价**：把状态多向前外推 1 步会导致 DP 误以为末端已到位而提前张爪释放方块或过早下压，同样导致叠放失败。两类接触风险相互制衡，使比值落在中等偏保守区间，低于 Hopper 的强不对称悬崖。

无论校准结果是否落入该预测区间，均按预注册原则如实报告，绝不修改预测或重选校准场景。

---

### 3.3 留出阶段（seed 103–105，全新评测种子）

#### 1. 评测种子、场景与方法

- **训练 seed**：`103, 104, 105`（与校准 seed `101, 102` 严格分离）。
- **全新评测种子**：`eval_seed + 10_000_000 = 51_000_007 + 10_000_000 = 61_000_007`（与 `prepare_e6.py:31, 115` 完全一致），确保留出阶段既不复用校准 seed，也不复用主实验的回合种子序列。
- **场景（4 个）**：`clean_delay_0` + 3 个重点场景（`markov_switching`、`ood_changepoint`、`ood_drifting`），与 MuJoCo E6 留出（`clean_delay_0` + 重点场景，`E6_final_plan.md:64`）结构完全对称。
- **方法（6 个，按任务书要求）**：
  - `direct`（仅 `clean_delay_0`，用于逐位门控）
  - `in_order_age`
  - `full_hazard(24)`（StackCube v1 旧基线 $\tau=24$）
  - `full_hazard(12)`（同遗忘时间 $\tau=12$ 的平均法，用于剥离“$\alpha$ 校准”与“DP 状态均值重构”各自的贡献）
  - `upper_quantile(12, 0.90)`
  - `upper_quantile(12, α̂_StackCube)`（若 $\hat{\alpha}_{\text{StackCube}} = 0.90$，两套配置完全相同，自动去重只跑一次并注明，同 `E6_final_plan.md:74`）
- **`clean_delay_0` 门控精简说明**：建议在 `clean_delay_0` 上仅跑 `direct`、`upper_quantile(12, 0.90)` 与 `upper_quantile(12, α̂_StackCube)`（3 臂，验证两条分位数臂与 `direct` 的逐位一致性，完全满足 `E6_final_plan.md:75` 的门控要求），而不在 `clean_delay_0` 上重复运行不参与门控的 `in_order_age`、`full_hazard(24)`、`full_hazard(12)`（相比 `prepare_e6.py:158` 全跑 6 臂可节省 `180` 回合 ≈ `1.1 T4 小时`；如 Claude 偏好与 `prepare_e6.py` 逐格一致，亦可在第 2 轮讨论中切换为全跑 6 臂，Q5 已同时给出两档耗时）。

#### 2. 每 seed 每场景回合数选择（检验力分析）

**建议选择 `20` 回合/seed/场景**（而非沿用主实验的 10 回合）：

- **样本量对比**：主实验有 5 个 seed（10 回合/seed = **50 配对回合/场景**），而 E6 留出阶段只有 **3 个留出 seed**（`103, 104, 105`）。
  - 若留出仅跑 10 回合/seed：每场景仅 **30 配对回合**（每 seed 内仅 10 回合）。对于 0–100 pp 的占用率端点，单个回合占用率标准差通常在 `20–35 pp` `[推测]`，配对差值标准差约 `15–25 pp` `[推测]`；在 $n = 30$ 下标准误约 `2.7–4.6 pp`，95% 区间半宽约 `5.5–9.0 pp`，远大于无害/非劣门槛 $M = 3.0\text{ pp}$，会导致非劣性检验几乎必然因方差过宽而检验力不足。
  - 若留出跑 **20 回合/seed**：每场景 **60 配对回合**，3 个重点场景合并 **180 配对回合**，组内抽样方差减半（标准误降为原来的 $1/\sqrt{2}$），且直接与 MuJoCo E6 留出（20 回合/seed，`E6_final_plan.md:63`）以及 StackCube v1 原始配置（`eval_episodes = 20`）对齐。
- **统计局限提前声明**：3 个 seed 上的层次 bootstrap（先抽 seed 再抽回合）在 seed 层面只有 $3^3 = 27$ 种组合（与 MuJoCo E6 留出相同）；将每 seed 回合数提高至 20 可以压低组内噪声、避免区间被回合级随机性主导，但无法突破 3-seed 的跨 seed 自由度上限。这一特性应在结果解读中如实说明。
- **成本可控**：20 回合/seed 相比 10 回合仅增加约 `3.3 T4 小时`（`6.6 h` 对 `3.3 h`，详见 Q5），且作者已明确算力充足。

#### 3. 留出阶段预注册假设

所有区间均采用 **3 个重点场景（`markov_switching`、`ood_changepoint`、`ood_drifting`）等权合并**的配对层次 bootstrap **95% 区间**（与 `E6_final_plan.md:77` 一致），主端点 `mean_success_occupancy`（pp），无害/非劣门槛 $M = 3.0\text{ pp}$。

注意 StackCube 在校准前的先验定位不同于 HalfCheetah（我们尚未看到 StackCube 主实验，不知道固定 `0.90` 在 StackCube 上是表现优异还是像 HalfCheetah 那样受损）。因此不能像 HalfCheetah `E6-H1` 那样预设“必须严格击败 0.90”作为唯一主假设，否则一旦固定 `0.90` 已经接近最优、校准值与其持平（甚至 $\hat{\alpha}=0.90$），主假设就会机械失败。建议设置**主假设检验“安全非劣 + 击败旧平均法”**，并用**次要假设检验“相对固定 0.90 的优效性”**：

| 假设 | 地位与水平 | 通过条件（全部在 `mean_success_occupancy` 上判定） |
|---|---|---|
| **`SC-E6-H1`** | **主假设**（水平 0.05） | 以下 4 条**同时**满足：<br>① **门控**：`clean_delay_0` 上 `uq(12, α̂)` 与 `direct` 逐位一致；<br>② **无害**：3 个重点场景中**无任何场景**的 `uq(12, α̂) − in_order_age` 95% 区间上界 $< -3.0\text{ pp}$；<br>③ **不劣于固定 0.90**：3 场景等权合并的 `uq(12, α̂) − uq(12, 0.90)` 95% 区间下界 $\ge -3.0\text{ pp}$；<br>④ **优于旧平均法**：3 场景等权合并的 `uq(12, α̂) − full_hazard(24)` 95% 区间下界 $> 0$。 |
| **`SC-E6-H2`** | 次要假设（校准优效性，水平 0.05） | 3 场景等权合并的 `uq(12, α̂) − uq(12, 0.90)` 95% 区间下界 $> 0$。（若 $\hat{\alpha}_{\text{StackCube}} = 0.90$，差值恒为 0，记为 `equal_to_fixed_090`，不判通过也不作修改。） |

**描述性结果**：
- 报告全部 5 个时延方法两两配对差值及 95% 区间（含 `uq(12, α̂) − in_order_age`、`uq(12, α̂) − full_hazard(12)`、`uq(12, 0.90) − full_hazard(24)`、`full_hazard(12) − full_hazard(24)`），用于清晰拆分：
  1. 遗忘时间从 $\tau=24 \to 12$ 的贡献（`full_hazard(12) − full_hazard(24)`）；
  2. 单年龄分位数决策相对 DP 状态平均的贡献（`uq(12, α̂) − full_hazard(12)`）；
  3. 代价比校准相对固定 `0.90` 的贡献（`uq(12, α̂) − uq(12, 0.90)`）。
- 报告逐场景结果表与全部次端点（`success_at_end_rate`、`success_once_rate`、`mean_post_change_success_occupancy`）。

---

### 3.4 DP 新增 `cadr_oracle_age_offset` 的实现约束与单元测试清单

#### 实现隔离方案（最小侵入，不动默认 DP 路径）

1. 在 `src/dt_corl_delay/oracle_age_eval.py:17-19` 中将 `E6_AGE_OFFSET_SERIES` 扩展加入 `"ablation_v2_e6_calibration_stackcube"`（仍仅允许 `offset in (-1, 0, 1)` 与 `oracle_age_offset_start == "first_arrival"`）。
2. **不改写 `CadrDiffusionPolicyController` 默认 `posterior` / `oracle` / `cadr_oracle_age` 分支的任何逻辑**，而是新增专用子类（例如 `FirstArrivalOracleAgeOffsetDiffusionPolicyController(CadrDiffusionPolicyController)`，或通过受检基类/协议对接 `delayed_eval.py` 中的 `offset_controller` 与 `first_arrival_controller` 分支）。
3. 在 `delayed_eval.py:261-266` 中通过统一接口/基类识别 IQL 与 DP 两种偏移控制器（例如共用一个轻量基类/Protocol 或 `isinstance(..., (OracleAgeOffsetCadrController, ...))`），保持 `delayed_eval.py:290-292` 首包通知与 `363-371` 偏移统计断言原封不动。
4. 在 `maniskill_diffusion.py` 对应评估入口中，只有当 `configured_oracle_age_offset(config)` 返回非 `None` 时才实例化偏移控制器，并强制记录 `privileged_selected_age = True`。

#### 必须随实现 PR 提交的 5 类单元测试（保证默认路径逐位不变）

1. **默认 DP 路径逐位不变回归测试**：使用固定种子的轻量确定性假 DP 代理 + 假动力学模型，分别运行 `direct`、`full_hazard(24)`、`in_order_age`、`upper_quantile(12, 0.90)`、`cadr_oracle_age`，断言每步重构状态、`selected_age`、输出动作与诊断指标与修改前基线快照**逐位一致**（`np.array_equal`）。
2. **`offset = 0` 与 `cadr_oracle_age` 逐位等价测试**：在 `fixed_delay_2` 与 `fixed_delay_4` 上，比较 `cadr_oracle_age_offset(offset=0, start="first_arrival")` 与 `cadr_oracle_age`，断言每步 `selected_age`、`_state_history` 内容、每步执行动作、总回报与逐步成功数组**逐位完全一致**，且 `effective_offset_sum == 0`、`fully_clipped_steps == 0`。
3. **首包门控、每步偏移、`_state_history` 一致性与截断计数测试**：
   - 在 `fixed_delay_2`（首包在 step 2 到达）与 `fixed_delay_4`（首包在 step 4 到达）上验证：首包到达前 `offset_gated_off_steps` 严格等于 2 / 4 且选定年龄等于真实年龄；首包到达后**每一步**（包括非重规划步与重规划步）都施加偏移并计入 `offset_decisions`；
   - 断言 `decision_steps + gated_off_steps == episode_length`（`delayed_eval.py:366`）；
   - 在重规划步 `step = 8, 16` 拦截送入 `agent.get_action(observation_sequence)` 的 `obs_horizon = 2` 张量，验证帧 `t-1` 与帧 `t` 均由 `true_age + offset`（截断后）重构得到；
   - 验证 `fixed_delay_2` 与 `fixed_delay_4` 下 `±1` 偏移 `fully_clipped_steps == 0`；并额外构造 `fixed_delay_8` 测试用例，确认 `offset = +1` 会触发截断且 `fully_clipped_steps == offset_decisions`（证明截断统计真实生效）。
4. **动作块对齐测试**：在 `act_horizon = 8`、`horizon = 24` 下，验证偏移控制器的 `_replans == 3`、`mean_executed_chunk_length == 8.0`、`len(self._actions) == step` 在每步均成立，确保偏移不会破坏 rollout 使用的历史动作索引。
5. **配置隔离与防御性报错测试**：
   - 非 `ablation_v2_e6_calibration_stackcube` 系列请求 DP `oracle_age_offset` 时必须抛出 `ValueError`；
   - `oracle_age_offset` 与 `include_cadr_oracle_age=True`、`include_oracle_upper_bound=True` 或 `age_decision_rule="upper_quantile"` 同时出现时必须报错；
   - 缺少 `oracle_age_offset_start="first_arrival"` 或偏移超出 `{-1, 0, 1}` 时必须报错；
   - 评估返回结果中强制满足 `privileged_selected_age == True`；
   - 加载 `configs/generated_formal_v1_stackcube_synthetic_seed101.json` 时 `configured_oracle_age_offset` 返回 `None`，不触发任何新路径。

---

## Q4：论文写法（本轮不讨论）

按更新后的任务书 [GEMINI_STACKCUBE_V2_BRIEF.md](../GEMINI_STACKCUBE_V2_BRIEF.md)（PR #76），本轮不讨论论文表述与写作整合，先把实验设计定稿并执行完成；论文写作留待全部实验结束后按作者的 `paperwrite` 仓库规范统一进行。

---

## Q5：主要风险与 Tesla T4 时间估算

### 5.1 风险清单与缓解措施

| 编号 | 风险 | 严重度 | 缓解与预案 |
|---|---|---|---|
| R1 | **重训动力学模型验证 MSE 异常漂移**（超过 1.25× 门槛或某成员发散） | 高 | Q1 两层硬门槛；重训单独开 PR，先由 Claude 审查通过再进入任何评测；不达标即停，严禁私自改超参或换 seed。 |
| R2 | **StackCube 留出阶段 3-seed 检验力不足或方差偏大** | 中高 | 将 E6 留出从 10 回合提升至 **20 回合/seed**（每场景 60 配对回合，3 场景合并 180 回合），压低组内方差；同时报告次端点（`success_at_end_rate`、`success_once_rate`）作为诊断交叉印证。 |
| R3 | **动作块 `act_horizon=8` 缓冲了 `±1` 步偏移信号**，导致 `c_低估` 与 `c_高估` 绝对值偏小、信噪比偏低（类似 HalfCheetah 校准中遇到的宽置信区间，见 `E6_calibration_review.md:23`） | 中 | 校准使用 **20 回合/seed**（而非 10 回合）；在每步施加偏移保证 DP 观测窗 `obs_horizon=2` 两帧完整承载偏移；报告 2 场景各自代价与描述性 bootstrap 区间；严格遵循确定性公式与零分母回退（`0.50`），如实讨论校准精度边界。 |
| R4 | **$\hat{\alpha}_{\text{StackCube}}$ 出现线性低估（类 Hopper `E6-H2b`）或恰好落在 `0.90`** | 中 | 若 $\hat{\alpha}=0.90$，自动去重节省 ~1.5 h，`SC-E6-H2` 如实记为与固定值重合；若出现类似 Hopper/Walker2d 的 $\pm 1$ 线性低估（随机时延下大误差非线性惩罚导致 $\hat{\alpha}$ 略逊于 `0.90`），按预注册规则如实报告，与 `E6_holdout_review.md:28` 的统一机制解释呼应。 |
| R5 | **Colab T4 会话中断、ManiSkill/PhysX CPU 环境漂移** | 中 | 每个 ManiSkill 会话启动时严格执行两层预检（PickCube P2a seed 101 × `fixed_delay_8` × `in_order_age` 前 2 回合逐位核对 + StackCube 首格前 2 回合重复逐位核对，见 `E4E5_final_plan.md:36-41`）；按 seed 或模块分批落盘，避免长会话中途断线丢失进度。 |
| R6 | **重训动力学与原冻结 DP 混配导致可复现性或对比公平性隐患** | 中 | 全部 5/6 个对比方法（含 `full_hazard(24)`、`full_hazard(12)`、`in_order_age`、`upper_quantile`、`cadr_oracle_age`）均通过审核锁强制绑定同一套重训动力学检查点与 `state_mean`/`state_std`，对比绝对公平；同时在 `retrain_summary.json` 中完整归档重放数据 SHA-256、新检查点 SHA-256 与重训前后验证 MSE 对照。 |

### 5.2 Tesla T4 算力时间估算

**单回合基准换算依据**（来源于仓库已归档 T4 实测数据）：
- 由 `results/revision/T6/timing.csv`（PickCube DP，第 554–661 行）可知，在 Colab Tesla T4 上单次 DP 扩散重规划 `p95_ms ≈ 731–760 ms`（约 `0.75 s`/次），非重规划步 CADR rollout `p50_ms ≈ 2.4–11.2 ms`。
- StackCube 的 `max_episode_steps = 200`（`configs/generated_formal_v1_stackcube_synthetic_seed101.json:24`），`act_horizon = 8`，每回合需执行 25 次扩散重规划（$25 \times 0.75\text{ s} \approx 18.8\text{ s}$），加上 175 步 CADR 动力学展开与 `physx_cpu` 仿真开销，单回合耗时约 **`21–22 s`**（与 [E6_final_plan.md](E6_final_plan.md) 第 104 行已确认的“StackCube 1,100 回合 ≈ 6.7 T4 小时”完全一致：$1,100 \times 22 / 3600 = 6.72\text{ h}$）。

按 **`22 s/回合`** 保守口径核算各阶段 T4 耗时如下：

| 阶段 | 规模明细 | 回合数 | 估算 T4 小时 | 说明 |
|---|---|---:|---:|---|
| **1. 动力学模型重训** | 5 seeds × 20,000 steps（5 成员 MLP `[256, 256]`，batch 512，48 维状态）+ 验证评估 | — | **`0.5–0.6 h`** `[推测]` | 每 seed 约 6–7 分钟 `[推测]`（纯小 MLP 监督训练，无环境仿真） |
| **2. 两层预检** | PickCube P2a 2 回合硬件预检（约 3–4 会话）+ StackCube 首格 2 回合重复预检（各阶段） | ~20 | **`0.1–0.2 h`** | 含加载与 PhysX 初始化开销 |
| **3. StackCube 主实验** | 5 seeds × 10 ep × (`clean_delay_0` 2 臂 + 4 时延场景 × 5 臂) | **1,100** | **`6.7 h`** | 与 `E6_final_plan.md:104`（`6.7 h`）完全一致 |
| **4. StackCube E6 校准** | 2 seeds (`101, 102`) × 2 场景 (`fixed_delay_2/4`) × 3 偏移 (`-1, 0, +1`) × **20 ep** | **240** | **`1.5 h`** | 精确换算 $240 \times 22 / 3600 = 1.47\text{ h}$ |
| **5. StackCube E6 留出（推荐方案）** | 3 seeds (`103–105`) × **20 ep** × (`clean_delay_0` 3 门控臂 + 3 重点场景 × 5 臂) | **1,080** | **`6.6 h`** | 若 $\hat{\alpha} = 0.90$ 去重则为 `840` ep（**`5.1 h`**） |
| **合计（推荐配置）** | — | **2,440** | **`~15.5 h`** | **保守区间 `14.5–17.0 T4 小时`**（若 $\hat{\alpha}=0.90$ 约 `14.0 h`） |

**可选变体预算对照**（供 Claude 与作者决策）：
- 若 E6 留出阶段在 `clean_delay_0` 上与 `prepare_e6.py:158` 保持逐格一致（全跑 6 臂而非仅 3 门控臂）：留出增至 `1,260` ep（`7.7 h`），总计约 **`16.6 T4 小时`**（保守 `15.5–18.0 h`）。
- 若 E6 留出阶段改用 `10` 回合/seed（不推荐，见 Q3.3 检验力分析）：留出减至 `540` ep（`3.3 h`），总计约 **`12.2 T4 小时`**。

---

## 建议方案（可直接交给 Codex 的分阶段执行步骤）

定稿（`docs/revision/notes/StackCube_v2_final_plan.md`）由 Claude 与 Gemini 达成一致并合并后，按以下 4 步顺序推进；**每步均遵守“先提交实现 PR → Claude 审核合并 → Colab T4 执行 → 结果单独开 PR 经 Claude 审核锁定”的门控纪律**。

### 第 1 步：StackCube 动力学重训（分支 `codex/stackcube-v2-retrain`）
1. **实现 PR**：新增 `scripts/revision/retrain_stackcube_dynamics.py` 与单元测试：
   - 锁定候选 A `.h5`（`9f617dc3…`）与元数据 `.json`（`6a0eab8e…`）SHA-256；
   - 读取不可变 `configs/generated_formal_v1_stackcube_synthetic_seed10{1..5}.json` 并与对应 v1 归档检查点 `payload["config"]` 逐项交叉断言一致；
   - 调用未改动的 `train_cadr.py --dynamics-only` 输出至 `runs/revision_v2_dp_dynamics_stackcube_seed{seed}/`；
   - 自动计算并核验 Q1.3 两层质量门槛（硬结构精确匹配 + 1.25× 单步/8 步 MSE 上限），产出 `results/revision/StackCube_v2/retrain_summary.json` 与 `retrain_report.md`。
2. **执行与审核 PR**：在 Colab Tesla T4（`envs/maniskill-dp`）完成 5-seed 重训（约 `0.5–0.6 h`），提交结果 PR；Claude 审核并写入新动力学检查点 SHA-256 锁后，方可进入第 2 步。

### 第 2 步：StackCube 主实验（分支 `codex/stackcube-v2-main`）
1. **实现 PR**：新增 `scripts/revision/prepare_stackcube_v2_main.py`、`run_stackcube_v2_main.py`、`aggregate_stackcube_v2_main.py` 与单元测试（绝不修改 `results/revision/E4/decision.json` 或 `aggregate_e4.py` 中的已结案 E4 判定）：
   - 绑定第 1 步审核锁定的 5 个新动力学检查点 + 原冻结 DP 检查点 + 候选 A 数据集；
   - 复现 `E4E5_final_plan.md` 第 1 节的全部 5 场景、5 方法、10 回合/seed（共 1,100 回合）及 `seed 101` 计时；
   - 接入两层预检（PickCube P2a 2 回合硬件门控 + StackCube 首格 2 回合重复门控）；
   - 实现 Q2.3 预注册独立判定（`SC-H1` Rüger 3 取 2 @ 95% CI、`SC-H2`、`SC-F1..F3` 与结论映射），输出至 `results/revision/StackCube_v2/main/`。
2. **执行与审核 PR**：在 T4 运行 1,100 回合（约 `6.7 h`），提交结果 PR 交 Claude 审核。

### 第 3 步：DP 偏移功能与 StackCube E6 校准（分支 `codex/stackcube-v2-e6-impl`）
1. **实现 PR**：
   - 在 `oracle_age_eval.py`、`maniskill_diffusion.py`、`delayed_eval.py` 中新增隔离的 DP 首包门控每步偏移控制器（白名单 `"ablation_v2_e6_calibration_stackcube"`），并补齐 Q3.4 所列全部 5 类单元测试，确保默认 DP 路径逐位不变；
   - 新增 `prepare_stackcube_v2_e6.py`、`run_stackcube_v2_e6.py`、`aggregate_stackcube_v2_e6.py` 及单元测试，实现校准阶段（seed 101/102，`fixed_delay_2`/`4`，`±1/0`，20 回合/seed，共 240 回合）、确定性 $\hat{\alpha}_{\text{StackCube}}$ 计算、`SC-E6-H0` 方向性检验，以及留出阶段（seed 103–105，`eval_seed = 61_000_007`，20 回合/seed，`SC-E6-H1`、`SC-E6-H2`）代码与审核锁机制。
2. **校准执行与锁定 PR**：合并后在 T4 运行第一阶段 240 回合（约 `1.5 h`），提交校准报告 PR；由 Claude 独立复算并锁定 `review_lock.json` 中的 $\hat{\alpha}_{\text{StackCube}}$ SHA-256。

### 第 4 步：StackCube E6 留出检验（分支 `codex/stackcube-v2-e6-holdout`）
1. 基于 Claude 锁定的 $\hat{\alpha}_{\text{StackCube}}$ 生成冻结留出工作单，在 T4 执行两层预检与留出评测（`1,080` 回合 ≈ `6.6 h`；若 $\hat{\alpha}=0.90$ 去重则为 `840` 回合 ≈ `5.1 h`）。
2. 提交最终结果 PR（含 `decision.json`、`pooled.csv`、`per_scenario.csv`、次端点表与全量配对差值），由 Claude 审核合并。

---

### 提请 Claude 在第 1 轮审阅中重点确认的 3 处设计选择

1. **Q1.3 重训质量门槛**：是否同意“硬结构精确匹配 + 归档均值与最差值 `1.25×` 单步/8 步 MSE 上限”的两层门槛？
2. **Q3.3 留出 `clean_delay_0` 臂数与回合数**：是否同意留出采用 `20` 回合/seed，且 `clean_delay_0` 仅跑 `direct` + `uq(0.90)` + `uq(α̂)` 3 个门控臂（`1,080` 回合 / `6.6 h`），还是希望与 `prepare_e6.py` 逐格一致跑全 6 臂（`1,260` 回合 / `7.7 h`）？
3. **Q3.3 `SC-E6-H1` 主假设定义**：在尚未观察 StackCube 主实验结果的前提下，将 `SC-E6-H1` 设为“门控通过 + 无害 + 对 `0.90` 非劣（$\ge -3.0\text{ pp}$）+ 严格优于 `full_hazard(24)`（$> 0$）”，并将“严格优于 `0.90`”设为次要假设 `SC-E6-H2`，是否恰当？
