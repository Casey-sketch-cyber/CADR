# StackCube 数据阻塞、E4 结论与后续突破实验分析（第 1 轮，Gemini）

> 对应任务书：`docs/revision/GEMINI_E4_STACKCUBE_BRIEF.md`（2026-12-07，含“原始 StackCube HDF5 已确认本地遗失”补充）  
> 依据材料：`docs/revision/notes/E4E5_interim_review.md`、`docs/revision/notes/E4E5_final_plan.md`、`results/revision/E4/mujoco/`、`results/revision/E5/`、PR #60 及相关源码。  
> **硬性约束遵守声明**：已锁定的 E4/E5 假设、门槛和既有情形 A/B/C 写法一律不作任何修改；任何在看到结果之后提出的诊断或补充实验均明确标注为**探索性**或**独立新阶段预注册（E6/E7）**；本轮仅分析设计，不改代码、不跑 GPU。

---

## Q1：StackCube 能否在“内容等价”的前提下运行？

### 1. 源码逐行审计：StackCube 评测实际从演示数据读取哪些量？

逐行检查 `src/dt_corl_delay/evaluate_maniskill_cadr_diffusion.py`、`src/dt_corl_delay/maniskill_diffusion.py`、`src/dt_corl_delay/offline_data.py` 与 `src/dt_corl_delay/train_cadr.py`，结果非常清晰：

| 调用入口与代码位置 | 从演示 HDF5 / JSON 读取的内容 | 是否影响闭环回合结果？ | 影响路径说明 |
|---|---|---|---|
| `load_official_diffusion_agent` (`maniskill_diffusion.py:87-147`) | 仅调用 `_dataset_dimensions(dataset_path)`，读取首条轨迹的 `obs.shape[-1]`（`observation_dim`）和 `actions.shape[-1]`（`action_dim`）；以及计算文件 `_sha256` 记入 provenance。 | **不读取数值，仅用维度初始化网络** | 官方 ManiSkill 状态 DP 的输入**不经过数据集归一化**（`maniskill_diffusion.py:199-205, 428-434`），所有网络权重全部来自冻结的 `policy_checkpoint_path`（`ema_agent`）。因此 `direct` 基线对 HDF5 数值完全不敏感（只要维度一致）。 |
| `load_offline_transitions` → `load_maniskill_transitions` (`evaluate_maniskill_cadr_diffusion.py:147`, `offline_data.py:145-270`) | 读取配对 `.json`（仅写入 `metadata["environment"]`）；读取 HDF5 中每条轨迹的 `obs`、`actions`、`rewards`、`terminated`、`truncated`、`success`。 | **仅 `state_mean` 与 `state_std` 两个 `float32` 向量影响回合结果**（外加 `state_dim`、`action_dim` 维度检查） | `evaluate_maniskill_cadr_diffusion.py:157-158, 177-178` 仅将 `dataset.state_mean`、`dataset.state_std` 传入 `CadrDiffusionPolicyController`；`actions`、`rewards`、`terminated`、`truncated`、`success` 与 `next_observations` 在评测期**从未被使用**。 |
| `CadrDiffusionPolicyController.act` (`maniskill_diffusion.py:364, 415-416`) | 使用 `(observation - state_mean) / state_std` 归一化后送入冻结 `DeltaDynamicsEnsemble`，再以 `reconstructed * state_std + state_mean` 反归一化送入 DP。 | **直接影响所有 CADR-DP 变体**（`full_hazard`、`in_order_age`、`upper_quantile`、`cadr_oracle_age`） | 在 `clean_delay_0`（`exact_current_observation=True`）时绕过动力学前推，因此不受影响；但在所有时延场景中，`state_mean`/`state_std` 必须与训练冻结动力学模型 `formal_v1_dp_dynamics_stackcube_seed{101..105}` 时使用的统计量一致，否则归一化输入分布偏移会导致冻结动力学预测失真。 |

**一个必须提前指出的关键事实（经源码核对）**：
- 与 IQL（`train_offline.py:43-44` 在 `checkpoint.pt` 中保存了 `state_mean` 和 `state_std`）不同，**CADR 动力学检查点保存函数 `_save_dynamics_checkpoint`（`train_cadr.py:210-235`）并未将 `state_mean`/`state_std` 存入 `dynamics_checkpoint.pt`**；官方 DP 检查点 `best_eval_success_once.pt` 也不含这两个统计量。
- 另一方面，HDF5 文件本身默认内嵌对象时间戳与 B-tree/chunk 容器元数据（`h5py` 默认 `track_times=True`），因此**即便两次 `replay_trajectory` 生成的数值数组逐位完全相同，文件级 SHA-256 也会不同**。PR #60 报告“重新生成的两个文件 SHA-256 都不一致”，可能源于两种截然不同的原因：
  - **情形 1（良性容器差异）**：两次重放的 `obs[:-1]` 数值逐位相同，SHA-256 差异仅来自 HDF5 容器时间戳/元数据或非 `obs` 辅助字段；
  - **情形 2（实质数据漂移）**：上游 ManiSkill 演示文件变化，或不同 CPU/PhysX 版本导致重放轨迹浮点漂移，从而改变了 `state_mean` / `state_std`。

### 2. 跑任何 StackCube 正式回合之前即可完成的“三层内容等价性检验”

由于原始 HDF5（`55,903,369` 字节，`sha256: c7a185b9...`，见 `docs/revision/handoff/data_index.csv` line 22）已确认遗失，建议在启动任何 StackCube 正式回合之前，由 Codex 在 CPU/单次短时 GPU 上执行以下**三层取证检验**（总计耗时 **< 5 分钟**）：

1. **第 1 层（两次重放文件 A vs B 的数值确定性检验，CPU，约 5 秒）**：
   - 对 PR #60 中重新生成的两份 HDF5 文件 `A`、`B` 分别调用 `load_maniskill_transitions`（或直接遍历 `h5py`）：
     - 核对轨迹键集合、`episodes`、`transitions`、`state_dim`、`action_dim` 是否完全一致；
     - 逐轨迹比对 `obs[:-1]` 的 `float32` 字节，并计算归一化统计量相对差异：
       $$\varepsilon_\mu = \max_i \frac{|\mu_{A,i} - \mu_{B,i}|}{\sigma_{A,i}}, \qquad \varepsilon_\sigma = \max_i \frac{|\sigma_{A,i} - \sigma_{B,i}|}{\sigma_{A,i}}.$$
   - 同时核对配对 `.json` 中剥离非决定性字段（如时间戳/路径）后的 `env_info` 与逐回合 `elapsed_steps`/`success` 是否一致。
2. **第 2 层（与作者本机留存的原始 v1 归档元数据 + 冻结动力学模型对齐检验，CPU/GPU，约 15 秒）**：
   - **2a 结构与摘要核对**：在作者本机留存的原归档 `artifacts/remote/formal_v1_dp_dynamics_stackcube_seed101/` 与 `formal_v1_dp_stackcube_seed101/run_manifest.json`（见 `docs/revision/handoff/RECOVERY_HANDOFF_2026-11-19.md` §1 与 `data_index.csv` line 23）中，核对原始记录的 `episodes`、`transitions`、`state_dim`、`action_dim`（以及若有 `maniskill_dataset_audit` 产物时的 `std_min`、`std_max`、`reward_mean`）是否与重放文件 `A` 完全一致。
   - **2b 冻结动力学 1 步 / 多步开环 MSE 反演核验（关键检验！）**：用重放文件 `A` 计算出的 `state_mean`、`state_std` 标准化轨迹，直接在前向模式（无训练）下评测已冻结的 `formal_v1_dp_dynamics_stackcube_seed101/dynamics_checkpoint.pt` 的 1 步（及验证窗口多步）归一化增量 MSE，并与原训练目录归档的最终验证 MSE 对比。**原理**：冻结 MLP 权重高度依赖训练期的 $(\mu, \sigma)$；若新旧数据分布或归一化参数发生实质偏移，1 步归一化 MSE 会出现明显跃升，反之则会与原训练终值高度吻合。
3. **第 3 层（行为复现核验，T4 GPU，约 3–5 分钟，仅在第 1、2 层通过后执行）**：
   - 使用重放文件 `A` 与冻结的 seed 101 DP + 动力学权重，运行 `fixed_delay_4` × `full_legacy`（沿用 v1 评测种子 `51000007`，前 20 回合），与作者本机归档 `artifacts/remote/formal_v1_maniskill_synthetic/episodes.csv`（`RECOVERY_HANDOFF_2026-11-19.md` §4）中的原 v1 seed 101 `fixed_delay_4` 结果（`success_once`、`success_at_end`、`success_occupancy`）逐回合对照。

### 3. 明确的通过 / 失败标准与处理方式

| 判定 | 具体定量标准 | 处理方式 |
|---|---|---|
| **通过（内容等价成立）** | 同时满足：<br>1）`A`、`B` 的 `episodes`、`transitions`、`state_dim`、`action_dim` 完全一致，且 $\varepsilon_\mu \le 10^{-5}$、$\varepsilon_\sigma \le 10^{-5}$（理想为 0，仅允许跨进程浮点舍入）；<br>2）`episodes`、`transitions`、`state_dim`、`action_dim` 与原 v1 归档元数据**完全一致**；<br>3）冻结 seed 101 动力学模型在重放文件 `A` 上的 1 步归一化 MSE 相对原归档最终验证 MSE 偏差 $\le 5\%$（若无原验证 MSE 记录，则要求第 3 层 `fixed_delay_4` 的 `full_legacy` 成功率与原 v1 归档相差不超过 $\pm 1$ 回合 / $\pm 5\ \text{pp}$ 且 `success_occupancy` 均值相差 $\le 2\ \text{pp}$）。 | 锁定重放文件 `A` 的新 SHA-256，在 E4 清单与论文附录中透明标注为 `regenerated_content_equivalent`（如实交代原始 HDF5 遗失及三层内容等价审计结果），然后按既有 `E4E5_final_plan.md` 方案执行 StackCube E4（1,100 回合，约 6.7 T4 h）。 |
| **失败（存在实质数据漂移）** | 满足任一条：<br>1）`episodes`/`transitions`/`state_dim` 与原 v1 归档不一致；<br>2）$\varepsilon_\mu > 10^{-4}$ 或 $\varepsilon_\sigma > 10^{-4}$；<br>3）冻结动力学 1 步归一化 MSE 相对原归档劣化 $> 10\%$，或第 3 层行为复现显著偏离原 v1（相差 $> 2$ 回合 / $> 10\ \text{pp}$）。 | **严禁在失配的冻结权重上硬跑 StackCube E4**（否则会人为污染所有 CADR-DP 变体）。不走“用新数据重训 5 套动力学”的分支（那会破坏冻结 v1 权重协议并引入额外变量），**正式放弃 StackCube 的 E4 运行**，按 Q2 规则报告 E4-H1，并将算力转向更具科学回报的 Q5 实验。 |

---

## Q2：StackCube 最终无法运行时，E4-H1 如何报告？（跑前锁定）

在 `docs/revision/notes/E4E5_final_plan.md` 第 3 节与 `scripts/revision/aggregate_e4.py:212-230` 锁定的规则下，E4-H1 是 Walker2d 与 StackCube 上的联合 Holm–Rüger 检验（强意义 $\text{FWER} \le 0.05$）。当前已完成的 Walker2d 结果（`results/revision/E4/mujoco/report.md`、`paired.csv`）为：
- 无害门控通过（0/8 伤害场景，`M = max(100, 0.03 × 6106.08) = 183.18`）；
- 第 1 步（双侧 97.5% CI）：`0/4` 重点场景下界 $> 0$（不通过）；
- 第 2 步（双侧 95% CI）：`1/4` 重点场景下界 $> 0$（仅 `ood_support_shift` `+295.3 [+21.5, +580.9]`，低于 `2/4` 门槛，亦不通过）；
- 尽管 4 重点场景等权均值描述性为正（`+156.4 [+14.6, +300.4]`，相对 `full_hazard(48)` 为 `+445.3 [+195.6, +681.2]`），但 Walker2d 单独无法使 E4-H1 通过。

**在看到任何 StackCube 结果之前，预先锁定 StackCube 缺失时的 E4-H1 报告规则**：

1. **确证判定结论必须写成“未获确证 / 不通过（Not Confirmed）”——并同时注明协议执行状态为“未按原计划完成（Incomplete: StackCube omitted due to unrecoverable HDF5）”**。
   - **为什么不能只写成模糊的“无法评估”？** 因为已完成的 Walker2d 支线已经在 97.5%（0/4）和 95%（1/4）两级门槛下**明确未达优效标准**；按预注册统计纪律，一个确证性假设族只要没有任一支线获得确证，就不能因为另一支线缺失而悬置或暗示“本来可能通过”。必须保守地记为 **`incomplete_not_confirmed`（E4-H1 未获确证）**。
   - **为什么也不能把 StackCube 写成“实验失败”？** 因为 StackCube 并非跑出负结果，而是因上游原始重放数据遗失且未通过内容等价检验而未执行。把“未运行（data-recovery blocked）”与“已运行但未通过（Walker2d safe parity）”分栏写清，既严格诚实，又避免误导审稿人。
2. **论文标准表述（锁定）**：
   > “预注册跨任务确证性假设 E4-H1（Walker2d 与 StackCube 联合 Holm–Rüger 检验）未获确证。在已完成的 Walker2d 上，零重调参的 `upper_quantile(12, 0.90)` 相对 `in_order_age` 达到安全持平（8 个场景无显著伤害，4 个重点场景等权均值 `+156.4 [+14.6, +300.4]`），但在 97.5%（0/4）和 95%（1/4）水平下均未达到 2/4 重点场景的 Rüger 优效门槛；另一原计划分支 StackCube 因原始重放演示 HDF5 不可恢复且重新生成文件未通过内容等价检验而未纳入冻结权重评测。因此，本文不宣称固定参数 `(τ=12, α=0.90)` 相对 `in_order_age` 具有跨任务确证优效性。”

---

## Q3：补定两种结果组合的论文写法（修复 `aggregate_e4.py` 中的 `unmapped` 空洞）

查阅 `scripts/revision/aggregate_e4.py:306-320` 可知，原 `writeup_case` 分支只覆盖了：
- `C`：`walker == "transfer_failed"` 或 `not h1["passed"]`；
- `B`：`walker == "positive_transfer"` 且 `halfcheetah == "transfer_failed"`；
- `A`：`walker == "positive_transfer"` 且 `stack != "transfer_failed"` 且 HalfCheetah 满足预测或未优效。

由于 Walker2d 实测落入 `safe_parity`（非 `positive_transfer` 也非 `transfer_failed`），且 HalfCheetah 已触发 F2（`transfer_failed`），若 StackCube 通过第 1 步（`positive_transfer`），现有代码就会落入 `else: writeup = "unmapped"`。下面在看到任何 StackCube 结果之前，预先锁定这两种组合的正式映射与论文写法：

### 组合 1：Walker2d 安全持平（`safe_parity`）+ StackCube 确证（`positive_transfer`）+ HalfCheetah 触发 F2

建议在 `aggregate_e4.py` 中将其映射为新情形 **`D`（跨架构部分确证 + 边界条件清晰）**：
- **统计地位**：
  - **E4-H1 通过（强 FWER $\le 0.05$）**：由 StackCube 在第 1 步（双侧 97.5% CI 上 $\ge 2/3$ 重点场景 $> 0$）且 Walker2d 与 StackCube 均通过无害门控驱动；
  - **Walker2d 单独未确证**：诚实标为 `safe_parity`（无害、4 重点场景均值 `+156.4 [+14.6, +300.4]`、相对 `full_hazard(48)` 均值 `+445.3 [+195.6, +681.2]`，但 H2 2/4 未达 3/4 门槛）；
  - **HalfCheetah 触发 F2**：方向性预测成立（`0.59% < 2.56% < 7.74%`），但相对 `full_hazard(48)` 均值为 `-341.6 [-509.6, -192.9]`。
- **锁定论文写法**：
  1. 宣称**有条件的跨架构泛化**，而不宣称“全任务固定参数通用最优”：零重调参的 `upper_quantile(12, 0.90)` 从单步 IQL（Hopper）成功迁移至 8 步动作块 Diffusion Policy（StackCube）并获得确证性提升，同时在 Walker2d 和 Hopper 实测 5G/WiFi trace 上保持安全持平与正均值趋势；
  2. 显式界定两条适用边界：（a）在会摔倒/失稳或精密操作任务上，偏旧单一年龄决策整体优于或安全匹配旧版后验平均与 `in_order_age`；（b）在无终止悬崖的 HalfCheetah 上，固定高分位数 $\alpha=0.90$ 过度保守（触发 F2），印证了最优分位数受任务代价比约束的理论边界。

### 组合 2：Walker2d 安全持平（`safe_parity`）+ StackCube 安全持平 / 迁移失败 / 缺失

在 `aggregate_e4.py` 中直接归入既有的 **`C`**（若 StackCube 缺失则记录子状态 `C_incomplete_no_stackcube`，若已运行未通过则记录 `C_complete`）：
- **关键措辞修正（不改变情形 C 的保守边界，仅修正事实描述）**：原 `E4E5_final_plan.md` 第 4 节对情形 C 的触发描述偏重“Walker2d 迁移失败”，但实测中 Walker2d 并未触发 F1/F2（是 `safe_parity` 而非负迁移）。因此在采用**情形 C 的保守结论范围**时，须准确表述为“E4-H1 未获确证（Walker2d 为安全持平，StackCube 为安全持平/未通过/缺失）”，不要把 Walker2d 误写成负迁移。
- **锁定论文写法**：
  1. **不宣称固定 `(12, 0.90)` 跨任务确证优于 `in_order_age`**；
  2. 将论文的核心确证贡献聚焦于三点：（a）机制剖析（M1 动作混合模糊 + M2 不对称年龄误差悬崖 + D-M4′ 终止前分布外状态误差）；（b）统一的上分位数单年龄决策族（将 `in_order_age` 统一为 $\alpha=1$ 特例），在 Hopper 留出种子（E3 全部通过）与实测 5G/WiFi trace（E5 全部通过）上获得严格确证；（c）跨任务安全性与机制边界（E4 显示固定 `0.90` 在 Walker2d 安全持平且相对旧基线均值 `+445`，在 HalfCheetah 上验证了相对增益单调递减预测 `0.59% < 2.56% < 7.74%` 并通过 F2 揭示了非终止任务的边界，自然引出按代价比校准 $\alpha$ 的研究方向）。

---

## Q4：论文故事的调整与定位校准

### 1. 现有全部实证结果拼出的完整科学图景

把 E1–E5 的实测数字放在一起看，其实呈现出了高度自洽、甚至比“一个超参横扫全部任务”更有学术深度的规律：

| 任务 / 评测 | 动力学与信道特征 | `uq(12,0.90) − in_order` | `uq(12,0.90) − full_hazard` | 核心机制解读 |
|---|---|---:|---:|---|
| **Hopper 合成（E3 留出 3 seed）** | 单足强失稳悬崖；合成强非平稳 | 4 场景均值 `+262.1` (**+7.74%** clean)；2/4 显著（H1 通过） | 3/4 显著（`+1133/+383/+837`，H2 通过） | E1 实测 $c_{\text{低估}} \gg c_{\text{高估}}$（`fixed_2` 上 `2224` vs `488`，隐含 $\alpha^* \approx 0.82$；`drifting` 截断校准后 $\approx 0.92$），高 $\alpha$ 单年龄正中靶心。 |
| **Hopper 实测 trace（E5, 5 seed）** | 5 条实测 5G/WiFi（native & x4） | native `-25.8 [-79.6, +24.9]`；x4 `-8.3 [-63.1, +43.1]`（0/10 害） | native `+347.1`；x4 **`+934.7 [+816.8, +1046.0]`** | **由 `results/revision/E5/trace_distribution.csv` 可给出精准机制解释**：除 `5g_tmobile_x4` 乱序到达率高达 **8.57%**（且 0% 触顶中断），其余 trace 乱序率极低（native 仅 `0.01%–0.51%`，verizon_x4 `1.28%`，atnt_x4 `2.52%`）或有 `19.13%` 丢包触顶（`wifi_internet`）。**恰恰在最高乱序率且无大规模中断的 `5g_tmobile_x4` 上，`upper_quantile` 相对 `in_order` 显著提升 `+262.4 [+100.5, +426.3]`**（相对 `full_hazard` 提升 `+1116.1`）！乱序少时 `in_order_age` 本身已近精确，两者自然持平。 |
| **Walker2d 合成（E4, 5 seed）** | 双足失稳但中低时延容忍度高于 Hopper（`clean=6106.1`） | 4 场景均值 `+156.4 [+14.6, +300.4]` (**+2.56%** clean)；5/6 随机场景为正，仅 `ood_support` (+295) 与非重点 `changepoint_in_support` (+236) 显著 | 4 场景均值 **`+445.3 [+195.6, +681.2]`**；OOD/Markov 大胜（`+1354/+418`），但 `drifting` (`-293`) 和 `iid` (`-179`) 上旧平均法反而更高 | 说明 Walker2d 在中低时延平稳/缓变阶段不容易立刻摔倒（Direct `iid` 仍有 `3277`，`full_hazard` 达 `6043` = 99% clean），`α=0.90` 在这些场景略偏保守，但在剧烈突变/切换悬崖下仍大幅胜过平均法。 |
| **HalfCheetah 合成（E4, 5 seed）** | 永不提前终止（固定 1,000 步，`clean=10620.0`） | 4 场景均值 `+62.4 [+1.5, +124.3]` (**+0.59%** clean，验证单调预测 `0.59% < 2.56% < 7.74%`) | 4 场景均值 **`-341.6 [-509.6, -192.9]`**（触发 F2：`drifting -756`、`ood_changepoint -453`） | 根源在于 `in_order_age`（$\alpha=1.0$）在 `drifting` 仅得 `44.3`（比 `full_hazard` `1016.2` 低 `972`），而 `cadr_oracle_age` 高达 **`4422.3`**！且把 $\alpha$ 从 `1.0` 略降到 `0.90` 就已把 `drifting` 从 `44.3` 抬升至 `260.0`（`+216`）。这清晰指向：**无终止悬崖时猜旧的代价极高，最优 $\alpha^*$ 远低于 0.90！** |

### 2. “成本不对称决定最优分位数”能否作为核心论点？还缺什么证据？

- **如果只用现有 E1–E5 数据**：只能作为**具有强实证支撑的机制解释（Mechanistic Explanation / Hypothesis）**，而**不能**宣称已经作为定量预测定律得到完整证明。原因有二：
  1. **缺少 Walker2d 与 HalfCheetah 的直接代价比实测**：目前只有 Hopper 跑了 E1（`D-M2′`）的 $\pm 1/\pm 2$ 年龄偏移实验；**无法从现有 E4 汇总数据中反推出 HalfCheetah 的 $c_{\text{低估}}$ 与 $c_{\text{高估}}$**——因为现有 E4 只跑了 5 个固定控制器（`direct`、`full_hazard`、`in_order`、`uq(0.90)`、`oracle`），没有受控的 `oracle + δ`（$\delta = \pm 1$）单步年龄偏移干预，无法分离低估与高估的边际损失（至多只能做探索性旁证：在 HalfCheetah `drifting` 上，从 $\alpha=1.0$ 降到 $\alpha=0.90$ 带来 `+216` 增益，而 `oracle − in_order = +4378`，暗示高估代价很大）。
  2. **HalfCheetah 上尚未区分 M2（有效年龄偏低）与 M1（多年龄动作平滑）的贡献**：`full_hazard(48)` 在 HalfCheetah `drifting` 上得 `1016`、高于 `uq(12, 0.90)` 的 `260`，但这 `+756` 中有多少来自“选了更年轻的有效年龄（$\approx 0.5$ 分位）”，又有多少来自“对多个年龄候选的动作取平均（方差缩减）”？如果不测试按代价比预测的较低 $\alpha$ 单年龄规则并与 `full_hazard` 对比，审稿人就会追问：“你们怎么知道不是因为非终止任务里动作平均本身就比单年龄好？”
- **如果补做 Q5 的 E6（代价比预测 $\alpha^*$ 实验）**：这个核心论点就能从“事后解释”升级为**“定量测量 → 公式预测 → 留出验证”的闭环理论贡献**，论文立意将显著拔高一个档次！

### 3. 题目与贡献措辞的收缩建议

- **无论是否补 E6，都必须放弃的过强宣称**：
  - 去掉“固定超参跨所有任务通用最优”、“全面超越所有基线”等表述；
  - 对 E5 实测 trace 如实表述为“大幅优于 `direct` 与 `full_hazard(48)`，与 `in_order_age` 总体安全持平，并在最高乱序率（8.57%）的 `5g_tmobile_x4` 上显著优于 `in_order_age`（`+262`）”。
- **建议题目方向（契合 *Applied Intelligence*）**：
  - 若**不补 E6**（偏机制剖析 + 边界界定）：*“Why Accurate Delay Inference Hurts Delayed Control: Asymmetric Age-Error Costs and Upper-Quantile Decision Rules for Frozen Offline Policies”*；
  - 若**补做 E6 且预测成立**（最强主线）：*“Cost-Asymmetric Age Decision for Frozen Offline Policies under Unknown Non-Stationary Observation Delays”*（把“测代价比 → 设分位数 $\alpha^*$”作为方法论核心）。
- **贡献点收缩（3 条精准贡献）**：
  1. **机制发现与分解**：揭示修正后的精确风险率后验平均（`full_hazard`）为何仍败给零参数 `in_order_age`，并用受控干预（E1、D-M4′、E3 四阶拆解）分离出动作混合模糊（M1）、非对称年龄误差代价（M2）与终止前分布外误差放大（D-M4′）；
  2. **统一的分位数决策框架**：提出基于内容约束风险率后验的 $\alpha$-分位单年龄决策族（`upper_quantile(τ, α)`），将 `in_order_age` 统一为 $\alpha=1$ 特例，并建立 $\alpha^* = c_{\text{低估}}/(c_{\text{低估}}+c_{\text{高估}})$ 的理论对应；
  3. **多任务与真实网络验证及适用边界**：在 Hopper 留出种子（E3）与 5 条实测 5G/WiFi trace（E5）上验证高 $\alpha$ 规则的有效性与安全性，在 Walker2d/HalfCheetah（E4）上刻画动力学终止结构对最优分位数的影响边界（若完成 E6，则进一步以预注册留出检验验证代价比公式对跨任务 $\alpha^*$ 的定量预测力）。

---

## Q5：补充实验评估与建议（突破而非简单收缩）

### 实验 1（强烈推荐，最高优先级）：E6——基于代价比 $\hat{\alpha}_{\text{task}}$ 的跨任务预测与留出检验（评估并完善 Claude 提案）

#### 1. 可行性评估（直接用现有 Hopper E1 数据做事后检验）
用仓库已归档的 Hopper E1 数据（`results/revision/E1/offset_summary/absolute.csv`、`offset_diagnostics.csv`）与 P2a oracle 参考值（`results/revision/E3/five_seed_summary.csv`）代入公式验算：
- `fixed_delay_2`（**0% 截断**，实际偏移精确为 `-1.0` / `+1.0`）：$R(0)\approx 3536.7$、$R(-1)=1312.7$、$R(+1)=3048.5$ $\implies \hat{c}_{\text{低估}} \approx 2224$，$\hat{c}_{\text{高估}} \approx 488$ $\implies \hat{\alpha}_{\text{Hopper}} = \frac{2224}{2224+488} = \mathbf{0.820}$；
- `drifting_to_long_delay`（`-1` 有 `52.6%` 截回 0，实际平均偏移 `-0.4736`；`+1` 为 `+1.0`）：$R(0)\approx 3444.5$、$R(-1)=1728.0$、$R(+1)=3109.1$ $\implies$ 单位步长归一化后 $\hat{c}_{\text{低估}} = 1716.5/0.4736 = 3624$、$\hat{c}_{\text{高估}} = 335.4$ $\implies \hat{\alpha}_{\text{Hopper}} = \mathbf{0.915}$。

**公式预测的 `0.82–0.92` 几乎精准命中了 Hopper E2 网格搜索出的 `0.90`！** 这说明 Claude 的提议具有极强的数学与实证可行性——而且注意看 Walker2d E4 数据（`results/revision/E4/mujoco/paired.csv`）：Walker2d 上 `uq(0.90)` 在 `drifting` (`-293`) 和 `iid` (`-179`) 上弱于 `full_hazard(48)`，很可能说明 Walker2d 的真实代价比略低于 Hopper（例如 $\hat{\alpha}_{\text{Walker2d}} \in [0.70, 0.85]$ `[推测]`），而 HalfCheetah 的代价比更低（$\hat{\alpha}_{\text{HalfCheetah}} \in [0.35, 0.60]$ `[推测]`）。E6 有望**同时扭转 HalfCheetah 的 F2 败局并进一步改善 Walker2d**，构建出一条横跨 Hopper → Walker2d → HalfCheetah 的三任务定量理论验证链！

#### 2. 必须提前规避的 3 个关键技术/统计陷阱

1. **陷阱 A（截断偏置与公式自由度）**：E1 的 `drifting_to_long_delay` 上 `-1` 偏移有 52.6% 被截回 0，导致直接用原始损失会低估 $c_{\text{低估}}$。
   - **解法**：阶段 1（代价比测量）改用**零截断的对称固定时延场景 `fixed_delay_2` 与 `fixed_delay_4`**（`offset ∈ {-1, 0, +1}` 时 0% 触碰 0 边界，`mean_applied_offset` 精确等于 $\pm 1.0$，且 `FirstArrivalOracleAgeOffsetCadrController` 在代码中已完备实现）。在跑前锁定唯一确定性公式（无人工微调空间）：
     $$\hat{c}_{\text{under}}^{(s)} = \max\!\left(0,\ \bar{R}_s(0) - \bar{R}_s(-1)\right), \qquad \hat{c}_{\text{over}}^{(s)} = \max\!\left(0,\ \bar{R}_s(0) - \bar{R}_s(+1)\right),$$
     对两场景等权平均后取：
     $$\hat{\alpha}_{\text{task}} = \text{round}_{0.05}\!\left(\operatorname{clip}_{[0.10,\ 0.95]}\!\left(\frac{\bar{c}_{\text{under}}}{\bar{c}_{\text{under}} + \bar{c}_{\text{over}}}\right)\right),$$
     若 $\bar{c}_{\text{under}} + \bar{c}_{\text{over}} = 0$ 则退回 `0.50`。严格仅使用 **seed 101、102** 计算，审核锁定进 PR 后再启动阶段 2。
2. **陷阱 B（M1 混杂风险：万一 HalfCheetah 上多年龄动作平均本身优于任何单年龄？）**：
   - 即使 $\hat{\alpha}_{\text{HalfCheetah}} \approx 0.50$ 大幅优于 `upper_quantile(12, 0.90)` 和 `in_order_age`，仍存在一种物理可能：在无终止悬崖的平滑连续控制任务中，多年龄动作平均（`full_hazard`）的方差缩减效应（M1 反转）使其仍略高于单年龄中位数。
   - **解法（双赢设计）**：阶段 2 在 HalfCheetah 和 Walker2d 上除运行 `upper_quantile(12, α̂_task)` 外，同时加跑同衰减的 **`full_hazard(τ=12)`**（成本仅约 +1.2 T4 h）。这样就能把效果干净拆成两段：
     - `upper_quantile(12, α̂_task) − upper_quantile(12, 0.90)`：纯 $\alpha$ 校准收益（检验理论预测方向）；
     - `upper_quantile(12, α̂_task) − full_hazard(48)`（及 `full_hazard(12)`）：检验“按代价比校准后是否消除 F2 负迁移”以及“M1 在非终止任务上是否反转”。无论哪种结果，科学结论都无懈可击！
3. **陷阱 C（种子 103–105 已在 E4 暴露过——如何杜绝“数据窥探”质疑？）**：
   - 虽然阶段 1 仅用 seed 101–102 且公式完全确定，但 E4 已经在 seed 103–105 的原 `eval_seed` 上跑过 `full_hazard(48)` 与 `upper_quantile(12, 0.90)`。如果阶段 2 继续复用 E4 的同一批回合种子，苛刻审稿人可能质疑“基于看过 103–105 结果后才决定做 E6”。
   - **解法（因作者明确计算资源充足，强烈建议采用“全新未见回合种子”）**：阶段 2 在留出训练种子 **seed 103、104、105** 上，采用**全新且未在任何历史实验出现过的评测种子**（例如 `eval_seed_e6 = eval_seed_v1 + 10_000_000`，每场景 20 回合），并在该全新回合集上配对运行 4 个控制器（`in_order_age`、`full_hazard(48)`、`full_hazard(12)`、`upper_quantile(12, 0.90)`、`upper_quantile(12, α̂_task)`，共 5 个方法）。如此一来，不仅训练种子（103–105）与校准种子（101–102）严格隔离，连**评测回合轨迹也 100% 是从未见过的全新样本**！

#### 3. E6 预注册假设与成本估算
- **阶段 1（校准，seed 101–102，20 回合/场景）**：
  - 任务：Walker2d、HalfCheetah（各跑 `fixed_delay_2`、`fixed_delay_4` × 偏移 `{-1, 0, +1}` = 6 组/seed × 2 seed = 240 回合/任务）；另补 Hopper `fixed_delay_4`（seed 101–102 × `{-1, 0, +1}`，120 回合）以保持三任务公式完全对称（Hopper `fixed_delay_2` 复用 E1 + P2a）。
  - **预注册方向检验（E6-H0）**：预测三任务实测代价比满足单调排序 $\hat{\alpha}_{\text{HalfCheetah}} < \hat{\alpha}_{\text{Walker2d}} \le \hat{\alpha}_{\text{Hopper}}$（或至少 $\hat{\alpha}_{\text{HalfCheetah}} < \min(\hat{\alpha}_{\text{Walker2d}}, \hat{\alpha}_{\text{Hopper}})$）。
  - 耗时：约 **1.5 T4 h**。
- **阶段 2（留出检验，seed 103–105，全新 `eval_seed_e6`，20 回合/场景，4 个重点非平稳场景 + `clean_delay_0`）**：
  - 任务：HalfCheetah（5 场景）、Walker2d（5 场景）。
  - 预注册假设（均在 95% 配对层次 bootstrap 水平，按任务分别报告）：
    - **E6-H1（HalfCheetah 扭转检验，主假说）**：在 HalfCheetah 4 个重点场景的等权均值上：
      1. `upper_quantile(12, α̂_HC) − upper_quantile(12, 0.90)` 的 95% 区间下界 $> 0$（证明按代价比下调 $\alpha$ 显著优于固定 `0.90`）；
      2. **消除 F2 负迁移**：`upper_quantile(12, α̂_HC) − full_hazard(48)` 的 95% 区间上界 $\ge 0$（不再显著输给旧后验平均法；若下界 $> 0$ 则为更强的直接反超）。
    - **E6-H2（Walker2d 保持/改善检验，次要假说）**：在 Walker2d 4 个重点场景等权均值上，`upper_quantile(12, α̂_W2D)` 保持显著优于 `full_hazard(48)`（95% 下界 $> 0$）且对 `in_order_age` 无显著伤害（4 场景无上界 $< -M_{\text{Walker2d}}$），同步比较 `upper_quantile(12, α̂_W2D)` 与 `upper_quantile(12, 0.90)`。
  - 耗时：
    - 若采用全新 `eval_seed_e6`（5 方法 × 3 seed × 5 场景 × 2 任务）：HalfCheetah `3.1 h` + Walker2d `2.7 h` ≈ **5.8 T4 h**（阶段 1 + 2 合计 **~7.3 T4 h**）；
    - 若复用 E4 `103–105` 基线仅跑 2 个新方法（`uq(α̂)` 与 `full_hazard(12)`）：阶段 2 仅 **~2.3 T4 h**（合计 **~3.8 T4 h**）。
- **对论文的改变**：如果 E6-H0 和 E6-H1 通过，论文从“Hopper 有效但 HalfCheetah 踩坑”一跃升级为**“提出并实验验证了由控制代价比决定的非对称年龄分位数理论：同一个无调参公式在三类不同动力学任务上自动预测出合理 $\alpha^*$，在失稳任务上取高分位避悬崖、在非终止任务上取中低分位消除 F2 崩溃”**——这是 *Applied Intelligence* 审稿人极难挑刺的完整科学闭环。

---

### 实验 2（备选 / P3 鲁棒性加固）：E7——放宽 `ack_lag = 1` 与零 ACK 丢包假设（Hopper）

- **要回答的问题**：`E2E3_final_plan.md` 第 5 节已预留此项。当前代码（`src/dt_corl_delay/delay_belief.py:82-83`）强制内容约束风险率后验要求 `ack_lag == 1`，`in_order_age` 也强制 `ack_lag == 1`（`controllers.py:177-180`）。审稿人极可能质疑：“如果回执延迟 $\ell > 1$（例如 $\ell \in \{2, 4\}$）或出现 10%–20% ACK 丢失，方法是否立刻崩塌？”
- **科学亮点**：当 $\ell > 1$ 或 ACK 丢包时，零参数基线 `in_order_age` 的严格年龄上界假设失效（`G_t` 落后实际到达时刻），而基于右删失 ACK 估计器（$c_{t,g} = t - g - \ell$）的分位数规则只要放开 `no_content` 或将内容约束推广为宽松上界，就能**原生兼容任意 $\ell \ge 1$ 与 ACK 丢包**，反而可能在弱通信条件下展现出 `in_order_age` 无法覆盖的结构优势 `[推测]`。
- **预注册方式与成本**：先提交小范围代码 PR（在 `channel.py` 支持可选确定性 ACK 丢包率、在 `upper_quantile` 支持 $\ell > 1$ 下的有效可行域/无内容约束模式并附单元测试），在 Hopper seed 103–105 的 4 个重点场景（20 回合）上对比 `direct`、`full_hazard(48)` 与 `upper_quantile(12, 0.90)` 在 $\ell \in \{2, 4\}$ 与丢包率 `{10%, 20%}` 下的性能退化曲线。耗时约 **3.5–4.5 T4 h**。
- **优先级建议**：**先做 Q1（StackCube 等价检验）与 E6（代价比 $\alpha^*$ 闭环）**；E7 放在 E6 之后作为 P3 鲁棒性附表，避免同时改核心代码和做主线实验分散精力。

---

## 建议方案（与 Claude 达成一致后可直接交 Codex 执行的步骤）

按优先级分三步推进，每一步均遵循“先审核/先定标准，再执行”原则：

### 步骤 1：StackCube 内容等价性取证（约 5 分钟，几乎零成本）
1. **Codex 提交小脚本/审计 PR（或直接运行 CPU 核验并提交报告）**：对两份重新生成的 StackCube HDF5 文件 `A`、`B` 执行 Q1 的第 1、2 层检验：
   - 对比 `A` 与 `B` 的轨迹键、`episodes`、`transitions`、`state_dim`、`action_dim`、`obs[:-1]` 字节差异，以及 $\varepsilon_\mu$、$\varepsilon_\sigma$；
   - 与作者本机归档 `formal_v1_dp_dynamics_stackcube_seed101/` 及 `formal_v1_dp_stackcube_seed101/run_manifest.json` 核对结构元数据；
   - 用冻结的 `formal_v1_dp_dynamics_stackcube_seed101/dynamics_checkpoint.pt` 在重放文件 `A` 上计算 1 步归一化 MSE，对照原归档验证 MSE（若通过且需最终确认，补跑 20 回合 seed 101 × `fixed_delay_4` × `full_legacy` 行为复现核验）。
2. **分支决策（严格按 Q1/Q2/Q3 跑前锁定规则）**：
   - **若等价检验通过**：更新 `aggregate_e4.py` 补入 `Case D`（`walker == safe_parity` 且 `stack == positive_transfer`），以 `regenerated_content_equivalent` 锁定文件 `A` 的 SHA-256，执行 StackCube E4 正式评测（1,100 回合，~6.7 T4 h），输出完整 E4 `decision.json`；
   - **若等价检验失败**：正式放弃 StackCube，更新 E4 汇总为 **`Case C_incomplete_no_stackcube`（E4-H1 = `incomplete_not_confirmed`）**，不再消耗 GPU 于 StackCube。

### 步骤 2：启动 E6——代价比预测 $\alpha^*$ 的跨任务预注册实验（最高学术回报，约 7.3 T4 h）
1. **Claude 与 Gemini 确认 E6 细则后，由 Claude 定稿 `notes/E6_final_plan.md`**，锁定：
   - 阶段 1 校准场景（`fixed_delay_2`、`fixed_delay_4`，`offset ∈ {-1, 0, +1}`，seed 101–102，20 回合，Walker2d + HalfCheetah + Hopper 补齐 `fixed_delay_4`）；
   - 确定性无自由度公式 $\hat{\alpha}_{\text{task}} = \text{round}_{0.05}(\operatorname{clip}_{[0.10, 0.95]}(\bar{c}_{\text{under}}/(\bar{c}_{\text{under}}+\bar{c}_{\text{over}})))$；
   - 阶段 2 留出检验（seed 103–105，建议采用全新未见 `eval_seed_e6`，4 重点场景 + `clean_delay_0`，对比 `in_order_age`、`full_hazard(48)`、`full_hazard(12)`、`upper_quantile(12, 0.90)`、`upper_quantile(12, α̂_task)`）以及 E6-H0 / E6-H1 / E6-H2 通过标准。
2. **Codex 分两个 PR 执行**：
   - `codex/E6-stage1`：运行阶段 1（~1.5 T4 h），提交三任务代价比与公式自动算出的 $(\hat{\alpha}_{\text{Hopper}}, \hat{\alpha}_{\text{Walker2d}}, \hat{\alpha}_{\text{HalfCheetah}})$，经 Claude 审核锁定；
   - `codex/E6-stage2`：运行阶段 2（~5.8 T4 h，全新 `eval_seed_e6`；若选复用 E4 回合则 ~2.3 T4 h），提交汇总表与 `decision.json`。

### 步骤 3（可选 P3 加固）：E7 通信假设鲁棒性附表（约 3.5–4.5 T4 h）
- 待步骤 1–2 尘埃落定、确定论文主线后，如审稿防御需要，再由 Codex 实施 Hopper 上 $\ell \in \{2, 4\}$ 与 ACK 丢包率 `{10%, 20%}` 的敏感性附表，补齐 Q7 中 R1 的最后一块拼图。

### 待与 Claude 重点确认的 3 个决策点
1. **StackCube 第 2 层核验材料**：作者本机归档 `formal_v1_dp_dynamics_stackcube_seed101/` 中是否保留了原训练最终验证 MSE 日志或数据集摘要（用于 2a/2b 核对）？若没有，是否直接以“第 1 层 `A == B` 数值一致 + 第 3 层 20 回合 `fixed_delay_4` `full_legacy` 行为复现”作为等价通过标准？
2. **E6 阶段 2 是否采用全新未见 `eval_seed_e6`**（多花 ~3.5 T4 h，但彻底杜绝任何“在已看过的 E4 103–105 回合上事后评估”的审稿质疑）？
3. **E6 阶段 2 是否纳入 `full_hazard(τ=12)`**（+1.2 T4 h），以在 HalfCheetah 上彻底拆清“低 $\alpha$ 单年龄”与“多年龄动作平均（M1）”的各自贡献？
