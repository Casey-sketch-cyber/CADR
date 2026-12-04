# E4/E5 跨任务与真实网络验证方案设计（第 1 轮，Gemini）

> 对应任务书：`docs/revision/GEMINI_E4E5_BRIEF.md`（2026-12-04）  
> 前序基线：E2 锁参 `upper_quantile(τ*=12, α*=0.90)`（`results/revision/E2/report.md`、`docs/revision/notes/E2_review.md`）；E3 Hopper 留出检验通过全部预注册假设（`results/revision/E3/decision.json`、`docs/revision/notes/E3_review.md`）。  
> 目标期刊：*Applied Intelligence*；GPU 预算约束：**15–20 Colab Tesla T4 小时**；本轮仅做设计分析，不改代码、不跑 GPU。

---

## 核心设计原则

1. **零重调参迁移（Zero-Retuning Transfer）**：严格沿用 Hopper E2 锁定的 `upper_quantile(τ=12, α=0.90)`，不在 E4/E5 任何新任务或 trace 上重新选参，彻底杜绝跨任务过拟合与樱桃采摘质疑。
2. **用机制分化代替盲目堆任务**：在 15–20 T4 小时内，优先把预算花在**5 个完整训练种子（seed 101–105）**与**三类机制互补的验证轴**上：
   - **同机制跨任务正迁移**（Walker2d：同样会摔倒提前终止的双足 IQL）；
   - **机制边界对照**（HalfCheetah：永不摔倒的 IQL，直接检验"无悬崖终止时低估/高估不对称性是否减弱"的理论预测）；
   - **跨策略架构迁移**（StackCube：8 步动作块、状态先聚合再单次扩散采样的 ManiSkill DP）；
   - **真实网络外推验证**（E5：5 条实测 5G/WiFi trace）。
3. **同卡同源与逐位可复现**：全部新评测均在 Colab Tesla T4 上配对运行，复用 P2a/E2/E3 时仅复用已验证的 Hopper 合成数据（0 新增 GPU 小时），跨任务绝不混用旧 AutoDL 归档或旧 `legacy_cdf` 基线。

---

## Q1：任务选择（15–20 T4 小时预算内）

### 建议任务组合

| 角色 | 任务 | 策略架构 | 动力学/终止特性 | 选入理由 |
|---|---|---|---|---|
| **E4 锚点（复用，0 h）** | **Hopper** | IQL（单步） | 不稳定单足，会摔倒提前终止 | P2a + E2 + E3 已完整覆盖 5 seed × 12 场景（seed 103–105 为留出验证），直接作为跨任务参照，**0 新增 GPU 小时**。 |
| **E4 主迁移任务 1（IQL）** | **Walker2d** | IQL（单步） | 不稳定双足，会摔倒提前终止 | 与 Hopper 共享"低估年龄 → OOD 姿态 → 摔倒终止"悬崖机制，是检验 `(12, 0.90)` 零重调参跨任务正迁移的最直接标的。v1 论文（`docs/CADR.pdf` Table 1–2）显示 Walker2d 时延退化极大、信噪比极高：CADR 相对 Direct 在 Drift/Markov/OOD change/Support shift 分别提升 `+3665`、`+4296`、`+1367`、`+695`，11 场景均值 `4189` vs Direct `699` / DT-oracle `3674`。 |
| **E4 机制边界任务（IQL）** | **HalfCheetah** | IQL（单步） | 永不提前终止（固定 1,000 步） | 正面回应任务书关于"HalfCheetah 不会摔倒，时延损失形态可能不同"的核心提示，并兑现 `docs/revision/notes/E2E3_final_plan.md` 第 5 节的既定规划。`docs/CADR.pdf` Table 1 显示 HalfCheetah 增益明显小于双足任务（Drift `+1439`、Markov `+293`、OOD change `+643`、Support shift `+58 [-38, 160]`）。将其作为**预注册的机制边界对照**，可以检验不对称损失理论（$\alpha^* = c_{\text{低估}}/(c_{\text{低估}}+c_{\text{高估}})$）在无摔倒悬崖动力学下的表现，化潜在弱点为理论佐证。 |
| **E4 主迁移任务 2（DP）** | **StackCube** | Diffusion Policy（`act_horizon=8`） | 固定 200 步、多阶段精密放置、未饱和 | 相比 PickCube（100 步，P2a 已证饱和）与 PegInsertionSide（300 步，耗时长 1.5 倍且增益更小），StackCube 是预算内分辨力与性价比最优的 DP 任务（详见下文对比）。 |
| **E5 实测网络外推** | **Hopper（实测 trace）** | IQL（单步） | 5 条实测 5G/WiFi trace | 与 E1/E2/D-M4′/E3 同一任务无缝衔接，验证从合成非平稳信道到真实网络突发/中断 trace 的外推效果（若总时长有富余，按优先级顺延补 Walker2d trace，见 Q6）。 |

### 为什么选 StackCube 而不选 PickCube 或 PegInsertionSide？

1. **为何放弃 PickCube 作为 E4 主任务**：P2a（`results/revision/T6/absolute_pickcube.csv`，seed 101–102）已证实 PickCube 在 `success_once` 和 `success_at_end` 上全面触顶——除 `fixed_delay_8`（`full_legacy` 87.5% / 72.5%）外，`full_hazard`、`in_order_age`、`cadr_oracle_age` 在 `fixed_1/2/4/8`、`ood_drifting`、`ood_changepoint` 几乎全部达到 `97.5%–100.0%`，连 `success_occupancy` 上 `in_order_age`（`26.55%–27.20%`）与 `cadr_oracle_age`（`26.95%–27.25%`）之间的差距也几乎为零。论文中直接引用 P2a 的 PickCube 数据作为"饱和基线"说明改用 StackCube 的合理性即可，无需再消耗新 GPU 预算。
2. **为何选 StackCube 而非 PegInsertionSide**：
   - **增益幅度与分辨空间更大**：`docs/CADR.pdf` Fig. 2 显示，StackCube 上 CADR-DP 相对 Direct DP 在 `Fixed 1/2/4` 提升约 `+40` 至 `+65 pp`，在 `Changepoint` 提升约 `+30 pp`，在 `Drift` 提升约 `+20 pp`，同时远离 100% 饱和上限；而 PegInsertionSide 的增益普遍更窄（约 `+5` 至 `+30 pp`，Fig. 2c），且动力学模型训练量是 StackCube 的 5 倍（`dynamics_training_steps: 100000` vs `20000`，见 `configs/generated_formal_v1_peginsertion_synthetic_seed101.json` 与 `configs/generated_formal_v1_stackcube_synthetic_seed101.json`），接触非线性更强，信噪比更低。
   - **T4 GPU 耗时低 1/3**：由 `results/revision/T6/timing.csv`（PickCube lines 554–661）可知，在 Tesla T4 上 DP 扩散重规划单次耗时约 `740–770 ms`（`p95_ms`），占单回合总耗时的 90% 以上。`act_horizon=8` 下，StackCube（`max_episode_steps=200`，每回合 25 次重规划）单回合耗时约 `22 s`，而 PegInsertionSide（`max_episode_steps=300`，每回合 38 次重规划）单回合约 `33 s`，慢 **1.5 倍**。
   - **控制接口一致**：StackCube 与 PickCube 均使用 `pd_ee_delta_pos`（PegInsertionSide 为 `pd_ee_delta_pose`），与既有 ManiSkill 评测管线最平滑兼容；且 `docs/revision/notes/E2E3_final_plan.md` 第 5 节已预先指定 StackCube。

### 为什么不加入 Adroit？

建议 **明确排除 Adroit（Door、Pen、Hammer、Relocate）**，理由完全可由仓库数据支撑：

1. **四个任务中三个在非平稳场景饱和或无增益，一个基线失效**：根据 `docs/CADR.pdf` Table 1–2（5 seed，100 配对回合）：
   - `Door`：无时延 Direct IQL 成功率仅 **3%**（11 场景均值 `0.033`，CADR `0.091`），基础策略几乎不可用；
   - `Pen` 与 `Relocate`：在 `Drift`、`Markov`、`OOD change` 三个核心非平稳场景下，Direct IQL 自身成功率已高达 **96%–100%**，CADR 差值仅为 `-0.06` 至 `+0.03`，完全没有空间区分 `upper_quantile` 与 `in_order_age` / `full_hazard`；仅 `ood_support_shift`（`+0.31` / `+0.85`）和 `fixed_delay_8` 有大差距；
   - `Hammer`：Direct IQL 在 `Drift / Markov / OOD change` 上为 65%–73%，旧版 CADR 在这三个场景的点估计反而为负（`-0.05`、`-0.01`、`-0.09`），仅 `ood_support_shift`（`+0.79`）显著为正。
2. **策略架构冗余且数据恢复成本高**：Adroit 同样使用单步 IQL，不增加新的策略家族维度，却需要额外下载校验 4 个 338–584 MB 的 Minari/D4RL HDF5 数据集（`docs/revision/handoff/data_index.csv` lines 8–15）。在 15–20 T4 小时硬约束下，加入 Adroit 会迫使 Walker2d/HalfCheetah/StackCube 缩减到 3 seed，反而损害统计效能。

---

## Q2：参数迁移与"迁移失败"预注册判定

### 1. 直接沿用 `τ=12, α=0.90`（零重调参）是否合适？

**完全合适，而且是跨任务可信度的必要条件。**

- **方法论层面**：`(τ*=12, α*=0.90)` 仅在 Hopper seed 101–102（E2）选定，并在 Hopper seed 103–105（E3）独立验证通过。跨任务零重调参直接回应审稿人最关心的问题："高分位数规则是通用决策原则，还是仅针对 Hopper 过拟合的超参？"
- **参数兼容性核查（按仓库配置逐项核对）**：
  - MuJoCo（Walker2d、HalfCheetah）合成配置及所有实测网络配置中，`posterior_memory_steps = 128`、`max_delay = 32`，旧版默认 `posterior_decay_time = 48.0`。沿用 `τ = 12` 时记忆窗口超过 10 个时间常数，截断误差可忽略，且能更快响应突变点与切换。
  - ManiSkill（StackCube）合成配置（`configs/generated_formal_v1_stackcube_synthetic_seed101.json`）中，`max_episode_steps = 200`、`change_step = 50`、`max_delay = 8`、`posterior_memory_steps = 64`、旧版默认 `posterior_decay_time = 24.0`。在此 200 步短回合下，`τ = 12` 比 `τ = 24` 更匹配 `change_step = 50` 的适应时间尺度，且记忆窗口 64 步覆盖超过 5.3 个时间常数。
  - **关键基线公平性提醒**：对比的旧版后验平均基线 `full_hazard` 必须采用**各任务自身 v1 配置的原始衰减时间**——即 MuJoCo 合成与实测网络用 **`full_hazard(τ=48)`**，StackCube 合成用 **`full_hazard(τ=24)`**（而非强行把 StackCube 的旧基线改成 48），避免人为削弱基线。
  - **DP 路径的机制差异需提前声明**：在 `src/dt_corl_delay/maniskill_diffusion.py`（lines 269–272, 388–392）中，`upper_quantile` 已原生实现；单一年龄选定 `k_α` 后，DP 先对 5 个动力学成员在 `k_α` 处重建的状态取均值，再送入扩散策略生成 8 步动作块（`act_horizon=8`）。由于开环动作块执行降低了每步状态误差向动作的放大频率，`upper_quantile(12, 0.90)` 相对 `in_order_age`（即 `α=1.0`）的分离度在 DP 上可能小于单步 IQL `[推测]`。这并不妨碍零重调参测试，反而凸显了预先定义"安全持平 vs 迁移失败"的必要性。

### 2. 预注册"迁移失败"判定标准与论文写作预案

为防止事后解释漂移，在运行前为每个新任务定义**三类互斥的迁移结果**（以锁定的 `upper_quantile(12, 0.90)` 评测结果为准，**严禁事后在 E4/E5 上重调 `τ` 或 `α`**）：

1. **正向迁移（Positive Transfer）**：满足该任务在 Q5 中的优效条件（相对 `in_order_age` 在重点场景上显著提升），**且**通过全场景无害门槛，**且**通过 `clean_delay_0` 逐位一致门控。
2. **安全持平 / 边界情形（Safe Neutral / Parity Transfer）**：未达到相对 `in_order_age` 的统计优效，但**未触发任何迁移失败条件**（全场景无显著伤害、相对 `full_hazard(legacy)` 不变差或显著更优、相对 `direct` 显著更优、`clean_delay_0` 逐位一致）。
3. **迁移失败 / 负迁移（Transfer Failure）**：在任一新任务上触发以下**任一条**即判为该任务迁移失败：
   - **（F1）对 `in_order_age` 造成显著伤害**：任一评测场景中，`upper_quantile(12, 0.90) − in_order_age` 的 95% 层次 bootstrap 区间**上界**严格低于该任务的尺度归一化伤害阈值 $-M_{\text{task}}$（定义见 Q5：运动控制为 $-\max(100,\ 0.03 \times \bar{R}_{\text{clean}})$，StackCube 主端点为 $-3.0\ \text{pp}$）；
   - **（F2）劣于旧版后验平均基线**：重点场景等权均值上，`upper_quantile(12, 0.90) − full_hazard(legacy)` 的 95% 区间**上界**严格小于 0；
   - **（F3）无时延一致性门控失败**：`clean_delay_0` 上与 `direct` 出现逐位不一致（属于实现/环境故障，立即中止排查）。

**触发不同结果时的论文写作预案（预先锁定）**：

- **情形 A（预期主路径）：Walker2d 正向迁移 + StackCube 正向迁移或安全持平 + HalfCheetah 安全持平或效应减弱**  
  → 主结论成立：高分位数单一年龄决策在不稳定控制任务上实现零重调参跨任务泛化，并安全迁移至扩散动作块策略；同时 HalfCheetah 的较小增益（或与 `full_hazard` 差距缩小）直接作为**机制边界证据**，印证"高 $\alpha$ 的收益来源于低估引发的不可逆终止悬崖，而非盲目高估年龄"。
- **情形 B：Walker2d 正向迁移，但 HalfCheetah 触发 F1/F2（负迁移）**  
  → **不重调 HalfCheetah 参数**。在主文中坦诚报告 HalfCheetah 负迁移，并结合 `cadr_oracle_age − in_order_age` 与 `in_order_age − full_hazard(48)` 诊断数据说明：无终止悬崖任务中 $c_{\text{低估}} / c_{\text{高估}}$ 明显低于双足摔倒任务，固定 $\alpha=0.90$ 过度保守。论文将明确界定 `α=0.90` 的适用域为"具状态崩塌/终止风险的控制任务"，并将自适应估计任务代价比 $c_{\text{低估}}/c_{\text{高估}}$ 列为未来工作。
- **情形 C：Walker2d 触发迁移失败（即便同为双足摔倒任务）**  
  → **立即停止宣称"通用零样本超参迁移"**。论文主叙事收缩为：第一部分（已通过 Hopper E1–E3 严格确证）的失败机制剖析（M1–M3 + D-M4′）与统一分位数决策族（将 `in_order_age` 纳入 $\alpha=1$ 特例）；第二部分诚实报告固定 `(12, 0.90)` 在 Walker2d 上的迁移局限，说明最优 $(\tau, \alpha)$ 依赖具体动力学与模型误差斜率。如需追加探索性诊断（例如检查 Walker2d 上 $\alpha \in \{0.75, 0.90, 1.0\}$），必须经作者与 Claude 另行批准，并在论文中严格标注为"事后探索性分析"，绝不改写 E4 确证结论。

---

## Q3：每个任务的方法、场景、Seed 与回合数

### 1. 最小方法集合与 P2a 复用分析

**核心 5 方法**（与任务书建议完全一致，覆盖全部科学问题）：
1. `direct`：无补偿下界（直接接收延迟观测的冻结策略）；
2. `full_hazard(legacy)`：修正后的后验平均旧范式基线（MuJoCo 合成与实测网络用 `τ=48`，StackCube 合成用 `τ=24`）；
3. `in_order_age`：零参数强基线（即分位数族 $\alpha=1.0$ 特例）；
4. `upper_quantile(τ=12, α=0.90)`：锁定主方法；
5. `cadr_oracle_age`：特权真实年龄上界（量化当前动力学模型下的可回收空间，尤其在 HalfCheetah 和 StackCube 上若 `upper_quantile` 与 `in_order_age` 接近，缺少 `oracle` 就无法区分"规则没做好"还是"已逼近上界"）。

> **为什么不额外跑 `full_legacy`、`ack_map_hazard`、`no_censoring`？**  
> 这三者在 Hopper（P2a + E2 + E3）上已完整走完四阶拆解与 H3 检验，跨任务阶段无需重复证明 M1–M3 的每一个中间环节，把预算集中给核心 5 方法和 5 个训练种子收益最高。

**P2a 复用核查**：
- **Hopper 合成（12 场景 × 5 seed）**：**100% 复用** P2a（`direct`、`in_order_age`、`full_hazard(48)`、`full_legacy`、`cadr_oracle_age`）+ E2（seed 101–102 `upper_quantile(12, 0.90)`）+ E3（seed 103–105 `upper_quantile(12, 0.90)`），**新增 0 GPU 小时**（呈现合并表时按 E3 规范标注 seed 101–102 曾用于选参）。
- **PickCube 合成（9 场景 × 2 seed）**：直接引用 P2a 归档说明饱和现象，**新增 0 GPU 小时**。
- **Walker2d、HalfCheetah、StackCube、E5 实测 trace**：P2a 未包含这些任务（`results/revision/T6/report.md` 仅有 Hopper 与 PickCube），且旧 v1 归档来自不同硬件/旧 `legacy_cdf` 路径，不能跨层混配，因此**全部在 Tesla T4 上全新配对运行**。

### 2. 场景选择：全部 12/9 场景 vs 精简核心场景？

基于 `results/revision/T6/timing.csv` 的实测 T4 步时做精确算账（见末尾预算推导）：
- **关键耗时事实**：
  1. 在 Hopper/Walker2d/HalfCheetah 上，5 个固定时延场景中的 `fixed_delay_16` 耗时占比极高（HalfCheetah 永不终止，单场景 20,000 步 × ~19.5 ms ≈ **6.5 分钟**，是 `iid_in_support` 的 7 倍！）；若 Walker2d 和 HalfCheetah 都跑满 12 场景 × 5 seed × 5 方法，仅这两个任务就需要约 **15–17 T4 小时**，彻底挤爆 StackCube 与 E5 预算。
  2. 在 Hopper E3（`results/revision/E3/five_seed_summary.csv` lines 13–55）中，5 个固定时延场景（`fixed_1/2/4/8/16`）上 `upper_quantile(12, 0.90)` 与 `in_order_age`、`cadr_oracle_age` **逐位相等（差值 0.0）**；而真正区分方法的是**非平稳随机场景**与**代表性长固定时延**（检验 `full_hazard` 滞后/混叠误差）。
  3. 在 StackCube 上，扩散重规划占总耗时 90% 以上（连 `direct` 每回合也要约 21–22 s），9 场景 × 20 回合 × 5 方法 × 5 seed 高达 **~27.5 T4 小时**，单任务就超过总预算上限。

因此，建议采用**"Hopper 完整 12 场景 + 跨任务聚焦核心场景"**策略，在严格控制总时长于 **18–19 T4 小时**内的同时，**每个任务都保住全部 5 个训练种子（seed 101–105）**：

- **Walker2d（IQL 主迁移）**：**6 个核心场景** = `clean_delay_0`（无时延一致性门控）+ `fixed_delay_8`（代表性长固定时延，对应 Hopper H3 中 `full_hazard(48)` 损失 `-947` 的敏感点）+ **4 个重点非平稳场景**（`drifting_to_long_delay`、`markov_switching`、`ood_support_shift`、`ood_changepoint`）。
- **HalfCheetah（IQL 机制边界）**：**5 个核心场景** = `clean_delay_0` + **4 个重点非平稳场景**（`drifting_to_long_delay`、`markov_switching`、`ood_support_shift`、`ood_changepoint`）。省略 `fixed_delay_8` 可直接省下 ~1.25 T4 小时（因 HalfCheetah 永不终止，单 `fixed_delay_8` 4 CADR 方法 × 5 seed 耗时约 1.23 h），且无时延门控与 4 个重点场景已完全覆盖边界检验所需。
- **StackCube（DP 跨架构主迁移）**：**5 个核心场景** = `clean_delay_0` + `fixed_delay_4`（`docs/CADR.pdf` Fig. 2b 中 StackCube 峰值增益场景，约 `+60 pp`）+ **3 个重点非平稳场景**（`markov_switching`、`ood_changepoint`、`ood_drifting`；注：StackCube v1 配置中无 `ood_support_shift`）。
  - *洁净门控小优化*：在 StackCube 的 `clean_delay_0` 上，只需运行 `direct` 与 `upper_quantile(12, 0.90)` 即可触发 `evaluate_maniskill_cadr_diffusion.py`（lines 278–300）的逐位一致性门控，省去另外 3 个与 `direct` 数学恒等的方法在 `clean_delay_0` 上的 0.9 h 冗余扩散采样（若审查偏好 5 方法全跑 `clean_delay_0`，仅增加 0.9 h）。

### 3. Seed 数与每场景回合数

- **强烈建议全任务采用 5 个训练种子（seed 101–105）**：E3 的实践已经表明，3 seed 下种子优先层次 bootstrap 只有 $3^3 = 27$ 种簇抽样，区间天然偏宽且对单个种子波动敏感；全部 10 个任务的 5 seed 冻结权重均已在本地（`docs/revision/DATA_RECOVERY.md`），E4/E5 无需保留选参种子，直接用满 5 seed 可获得 $5^5 = 3125$ 种簇抽样，区间精度大幅提升。
- **每场景回合数**：
  - **Walker2d、HalfCheetah、E5（Hopper 实测 trace）**：维持 **`20` 回合/seed**（每场景 100 配对回合），与 Hopper P2a/E3 完全一致。
  - **StackCube（DP）**：建议 **`10` 回合/seed**（5 seed 合计 **50 配对回合/场景**）。理由：
    1. 与仓库现有 v1 ManiSkill 实测网络配置一致（`configs/generated_formal_v1_stackcube_real_network_seed101.json` line 30 即为 `"eval_episodes": 10`）；
    2. 搭配连续端点 `mean_success_occupancy`（见 Q4），每回合值连续分布在 `[0, 100%]`，方差远低于二值 `{0, 1}` 端点；
    3. 相同 GPU 预算下，**`5 seed × 10 回合`（6.7 h）在层次 bootstrap 效能上严格优于 `3 seed × 20 回合`（8.0 h）**，因为跨训练种子方差（5 套独立 DP + 动力学权重）主导区间宽度。

---

## Q4：操作任务（StackCube）的预注册端点

### 仓库现有实现核查

`src/dt_corl_delay/delayed_eval.py`（lines 64–83, 416–438）**已原生计算并保存**以下 ManiSkill 端点，无需修改评测代码：
1. `success_rate` / `success_once_rate`：回合内至少有 1 步 `success == True`（二值 `{0, 1}`）；
2. `success_at_end_rate`：最终步（第 200 步）`success == True`（二值 `{0, 1}`）；
3. `mean_success_occupancy`：整个 200 步回合内 `success == True` 的时间占比（连续值 `[0, 1]`，P2a 以百分数 `%` 报告）；
4. `mean_post_change_success_occupancy`：仅限 `changepoint` 场景，$t \ge t_{\text{change}}$（StackCube 为 `change_step=50`）后的成功占比。

注：`first_success_step`（首次成功步数）**当前代码未实现**，且失败回合存在右删失（需人为截断赋值），同时无法惩罚"短暂堆上后又碰倒"的不稳定行为。

### 端点对比与锁定建议

| 端点 | 类型 | 优点 | 缺陷 | 本方案定位 |
|---|---|---|---|---|
| `success_once` | 二值 `{0,1}` | 与 v1 论文 Fig. 2 及 ManiSkill 惯例一致 | 易受瞬时误触干扰（短暂达标后滑落仍记 1）；中低时延下易趋近饱和；10 回合/seed 下离散步长 10 pp | **预注册次要端点**（保留以便与 v1 对照） |
| `success_at_end` | 二值 `{0,1}` | 排除瞬时误触，要求终态稳定堆叠 | 仍为二值指标，抽样方差大；无法区分"第 90 步稳稳堆好"与"第 190 步反复抖动勉强堆好" | **预注册次要端点**（终态稳定性解读） |
| **`mean_success_occupancy`** | **连续 `[0,1]`** | **同时刻画完成率、完成速度与堆叠保持稳定性**；无删失问题；已在 `delayed_eval.py` 与 `clean_equivalence` 门控中完整实现 | 绝对值天花板受任务最短完成步数限制（如 PickCube 无时延仅 `27.18%`），需对照 `clean_delay_0` 解读 | **预注册唯一主端点（跑前锁定）** |

**来自 P2a 的实证支持**（`results/revision/T6/absolute_pickcube.csv` lines 128–151）：即便在高度饱和的 PickCube `ood_changepoint` 上，`success_once` 与 `success_at_end` 上 `in_order_age` 与 `full_hazard` 仅差 `2.5 pp`（`100.0%` vs `97.5%`），但 `success_occupancy` 拉开了 **`+6.63 pp`**（`27.03%` vs `20.40%`），`post_change_success_occupancy` 拉开了 **`+8.83 pp`**（`36.03%` vs `27.20%`）。在更难的 StackCube（200 步，`CPUGymWrapper(ignore_terminations=True)` 不提前终止）上，`mean_success_occupancy` 的连续分辨力优势将更明显。

因此，**跑前锁定**：
- **主端点**：`mean_success_occupancy`（单位：百分点 `pp`），作为 StackCube 进入 E4-H1 / E4-H2 统计判定的唯一指标；
- **次要端点**：每张表同步报告 `success_at_end_rate`、`success_once_rate`，并在 `ood_changepoint` 同步报告 `mean_post_change_success_occupancy`。

---

## Q5：E4 预注册假设与族错误率（FWER）控制

延续 E3 的风格（`docs/revision/notes/E2E3_final_plan.md` 第 4 节）：仅设**唯一确证性跨任务主假设（E4-H1）**严格控制强意义族错误率 $\text{FWER} \le 0.05$；其余对比设为单独报告的预注册次要假设，不替代主结论。

### 1. 尺度归一化的无害门槛（Harm Margin）

因 Walker2d、HalfCheetah 回报尺度与 Hopper（无时延均值 `3482.75`，门槛 `-100` ≈ `-2.87%`）不同，StackCube 为百分点，预先统一无害阈值 $-M_{\text{task}}$（在各任务所有评测场景上检查 `upper_quantile(12, 0.90) − in_order_age` 的 95% 区间上界 $\ge -M_{\text{task}}$）：
- **MuJoCo 运动控制（Walker2d、HalfCheetah）**：$M_{\text{task}} = \max\!\left(100,\ 0.03 \times \bar{R}_{\text{clean}}\right)$，其中 $\bar{R}_{\text{clean}}$ 为该任务 5 seed 在 `clean_delay_0` 上 `direct` 的平均回报（无须提前猜测回报绝对值，且对 Hopper 自动退化为 `104.5 ≈ 100`）；
- **ManiSkill 操作（StackCube）**：主端点 `mean_success_occupancy` 上 $M_{\text{StackCube}} = 3.0\ \text{pp}$（同步在描述性检查中记录 `success_at_end` 是否出现上界 $< -5.0\ \text{pp}$）。

### 2. 唯一确证性主假设（E4-H1）与 FWER 证明

**定位**：检验锁定规则 `upper_quantile(τ=12, α=0.90)` 相对强基线 `in_order_age` 在**两个跨任务主迁移标的**（**Walker2d** [IQL 跨任务] 与 **StackCube** [DP 跨架构]）上的零重调参泛化能力。（HalfCheetah 因预期无摔倒悬崖、定位为机制边界检验，不纳入 E4-H1 的优效分子，而单列 E4-H3 独立报告。）

**单任务 Rüger 优效检验定义**（沿用 E3 的 Rüger 不等式，Rüger 1978, *Metrika* 25:171–178，对任意场景相关性均成立）：
- **Walker2d**（4 个重点场景：$M_1=4,\ k_1=2$）：在水平 $\alpha$ 下拒绝，当且仅当 4 个重点场景中至少 2 个的配对差双侧 $(1-\alpha)$ 层次 bootstrap 区间下界 $> 0$（单侧水平 $\alpha_{\text{elem}} = \alpha/2$）。由 Rüger 不等式，原假设下拒绝概率 $\le \frac{4}{2} \cdot \frac{\alpha}{2} = \alpha$。
- **StackCube**（3 个重点场景：$M_2=3,\ k_2=2$，主端点 `mean_success_occupancy`）：在水平 $\alpha$ 下拒绝，当且仅当 3 个重点场景中至少 2 个的配对差双侧 $(1-\alpha)$ 区间下界 $> 0$（保守取单侧 $\alpha_{\text{elem}} = \alpha/2$）。原假设下拒绝概率 $\le \frac{3}{2} \cdot \frac{\alpha}{2} = 0.75\alpha \le \alpha$。

**跨任务 Holm–Rüger 两步门控（严格控制强 FWER $\le 0.05$）**：
1. **跨任务安全前置门控（无害条件）**：Walker2d（全部 6 场景）与 StackCube（全部 5 场景）上，均**没有任何场景**的 95% 区间上界 $< -M_{\text{task}}$，且两任务 `clean_delay_0` 逐位一致门控均通过。（加入安全合取条件只会降低原假设下的拒绝概率，不会放大 FWER。）
2. **Holm 步降优效检验（2 个主迁移任务，全局 $\alpha_{\text{FWER}} = 0.05$）**：
   - **第 1 步（$\alpha_1 = 0.025$，对应双侧 97.5% 层次 bootstrap 区间下界 $> 0$）**：检查 Walker2d（4 取 2）与 StackCube（3 取 2）中是否**至少 1 个任务**通过。
   - **第 2 步（若第 1 步通过，对剩余任务用 $\alpha_2 = 0.05$，对应双侧 95% 区间下界 $> 0$）**：检查另一个任务是否也通过。

**FWER 严格性验证**：
- 全局原假设（两任务均无真实提升）下，第 1 步误拒概率由并集界得：
  $$\text{FWER}_{\text{global}} \le \frac{4}{2}(0.0125) + \frac{3}{2}(0.0125) = 0.025 + 0.01875 = 0.04375 < 0.05.$$
- 部分原假设（恰有 1 个任务为真、另 1 个为原假设）下，原假设任务至多在水平 $\alpha_2 = 0.05$ 下被检验（Walker2d $\le 0.05$，StackCube $\le 0.0375$）。
- 因此该程序在**任意任务内/任务间相关性下均严格保证强意义 $\text{FWER} \le 0.05$**，同时区分出两个清晰的确证层级：
  - **完全通过（第 1、2 步均通过）**：IQL 跨任务 + DP 跨架构双重显著正迁移；
  - **单任务通过 + 另一任务安全持平（第 1 步通过，第 2 步未通过，且两任务均无害）**：确证跨任务零重调参优效性，同时对另一架构给出"安全无退化迁移"的诚实边界结论；
  - **未通过（安全门控失败或第 1 步未通过）**：按 Q2 预案诚实报告，不改标准。

### 3. 预注册次要假设（单独报告，不替代 E4-H1）

| 假设 | 地位 | 对比对象 | 通过/解释标准（水平 0.05） |
|---|---|---|---|
| **E4-H2（相对旧后验平均基线）** | 预注册次要假设（按任务分别报告） | `upper_quantile(12, 0.90) − full_hazard(legacy)`（Walker2d `τ=48`；StackCube `τ=24`） | Walker2d：4 个重点场景中 $\ge 3$ 个 95% 区间下界 $> 0$；StackCube：3 个重点场景中 $\ge 2$ 个 95% 区间下界 $> 0$（`mean_success_occupancy`）。 |
| **E4-H3（HalfCheetah 机制边界检验）** | 预注册次要/诊断假设 | `upper_quantile(12, 0.90)` vs `in_order_age`、`full_hazard(48)`、`direct`、`cadr_oracle_age` | 1）安全检验：5 个场景无上界 $< -M_{\text{HalfCheetah}}$，且 $\ge 3/4$ 重点场景显著优于 `direct`；2）机制对照：同步报告 4 个重点场景上 `upper_quantile − in_order_age`、`in_order_age − full_hazard(48)` 与 `cadr_oracle_age − in_order_age`，并与 Hopper/Walker2d 对比，检验"无摔倒悬崖是否显著压缩不对称增益"。 |

---

## Q6：真实网络 Trace（E5）定位与时延核查

### 1. 定位：主证据还是补充？

建议将 E5 定位为**独立预注册的外推验证（External-Validity Evaluation / 准主实验）**：
- **放进正文主结果章节（不是扔进附录的小补充）**：*Applied Intelligence* 偏重工程与应用价值，仅靠合成马尔可夫/漂移信道容易被质疑脱离实际。用 5 条真实测量 trace（3 条 PAM 2025 多运营商 5G：`tmobile`、`atnt`、`verizon`，见 `docs/CADR.pdf` [29]；2 条 Windows 源绑定 WiFi：`wifi_gateway`、`wifi_internet`）验证零重调参的 `upper_quantile(12, 0.90)` 显著优于 `direct` 与 `full_hazard(48)` 且不劣于 `in_order_age`，是极具说服力的应用证据。
- **不并入 E4-H1 的 FWER 族，独立预注册为 E5 次要/外推检验**：原因有二——一是实测 trace 回放采用 `0.5 × RTT` 对称单程近似且维持 `ack_lag = 1`，物理假设不同于受控合成信道；二是 `wifi_gateway_native` 等低延迟 trace 大量步数处于 `delay = 0`，直接按场景计数做 Rüger 检验会受零时延场景稀释。因此，E5 采用**按缩放层级汇总的 5-trace 等权配对均值**作为主指标，并逐 trace 展开附表。

### 2. 时延范围是否在 `0..32` 内？是否需要截断或缩放？

经核对 `src/dt_corl_delay/network_traces.py`（lines 55–60, 153–175, 246–251）、`src/dt_corl_delay/wifi_traces.py`（lines 82–87, 135–139）及 `configs/generated_formal_v1_*_real_network_seed101.json`，**所有 5 条派生 trace CSV 均已在预处理阶段统一截断至 `[0, 32]`，无需评测期再做额外截断**：
- **离散化公式**：
  $$d = \min\!\left(32,\ \max\!\left(0,\ \left\lceil \frac{0.5 \cdot m \cdot \text{RTT}_{\text{ms}}}{50.0} - 10^{-12} \right\rceil - 1\right)\right), \quad m \in \{1, 2, 4\}.$$
- **截断与中断规则**：
  - 当 $0.5 \cdot m \cdot \text{RTT}_{\text{ms}} > 1650\ \text{ms}$（对应原生 `1×` 下 $\text{RTT} > 3300\ \text{ms}$、`2×` 下 $>1650\ \text{ms}$、`4×` 下 $>825\ \text{ms}$）时，直接截断到 `maximum_delay = 32`；
  - 5G 采样间隔落入 $(1000\ \text{ms},\ 5000\ \text{ms}]$ 的推断中断期（`is_inferred_outage=1`）以及 WiFi ping 失败样本，均直接映射为 `delay = 32`；间隔 $>5000\ \text{ms}$ 切分为新段（`segment_break_ms=5000.0`）；
  - 所有实测网络配置文件已统一设置 `"max_delay": 32`、`"posterior_memory_steps": 128`、`"posterior_decay_time": 48.0`，与派生 CSV 完全对齐。
- **必须补齐的一步低成本审计（0 GPU 耗时）**：5 条处理后 CSV 仅保存在作者本地（`docs/revision/handoff/data_index.csv` lines 28–32），仓库中未记录其精确分位数。E5 执行脚本开跑前应自动输出一张 **Trace 分布审计表**，逐条报告 `delay_steps_{x1,x2,x4}` 的 `p50/p95/p99/max`、`delay=0` 占比、触顶 `delay=32` 占比（区分 RTT 截断 vs 推断中断 `is_inferred_outage`）以及乱序到达率，直接写入论文数据说明，彻底消除黑箱质疑。
- **关于缩放层级（`native / x2 / x4`）的物理重构与预算取舍**：
  - **关键表述优化**：`x1 / x2 / x4` 在数学上**精确等价于**在同一条实测 RTT 轨迹上以 **`20 Hz (50 ms) / 40 Hz (25 ms) / 80 Hz (12.5 ms)`** 的控制频率运行！论文改用"控制周期 `50 ms`（native）与高频率 `12.5 ms`（4×）"表述，比 v1 的"四倍压力缩放"更具物理说服力。
  - **预算内任务与缩放选择**：主方案在 **Hopper（5 seed × 20 回合 × 5 方法）**上跑 **10 个场景 = 5 条 trace × `{native (20 Hz), x4 (80 Hz)}`**（约 `3.75 T4 h`），同时覆盖无缩放真实延迟与高控制频段突发/长尾压力；若 E4 实际耗时低于保守估计（见末尾预算），按以下优先级动用余量：
    1. 优先补齐 Hopper `x2 (40 Hz)`（+1.8 h，凑齐与 v1 Table 3 一致的完整 15 场景）；
    2. 其次加跑 Walker2d 5 条 trace × `{native, x4}`（+4.2 h，需预算允许）。
- **E5 预注册判定（单独报告，水平 0.05）**：
  - 在 `native` 与 `x4` 的 **5-trace 等权均值**上：`upper_quantile(12, 0.90)` 显著优于 `direct`（95% 区间下界 $> 0$）、不劣于 `in_order_age`（无单条 trace 区间上界 $< -100$），且在 `x4` 上 5-trace 均值显著优于 `full_hazard(48)`（95% 区间下界 $> 0$）；同步报告 `upper_quantile(12, 0.90) − in_order_age` 在两条缩放下的 5-trace 均值及逐 trace 区间。

---

## Q7：审稿人最可能的攻击点与前置补救措施

| 编号 | 审稿人最可能的攻击 | 严重度 | 现在（E4/E5 阶段）必须补救的动作 | 留待论文局限/P3 处理的部分 |
|---|---|---|---|---|
| **R1** | **`ack_lag = 1` 在真实网络 trace 上不现实**（前向延迟高达 5–32 步，凭什么 ACK 仅滞后 1 步？） | 高 | 在论文 §3.3 与 E5 明确澄清物理语义：`ack_lag = 1` 表示**接收端传输层/中间件向本地控制器的投递回执延迟**（包到达时刻 $g+d_g$ 之后 1 步由本地网络栈通报，见 `docs/CADR.pdf` §3.3），**而非**经由广域网往返传感器的 RTT 回传。 | 按 `E2E3_final_plan.md` 第 5 节，在 P3 补一张 Hopper 敏感性附表（$\ell \in \{2, 4\}$ 与 10%–20% ACK 丢失）。 |
| **R2** | **单任务选参 + 跨任务挑选有利任务/场景（隐藏多重检验）** | 高 | 1）零重调参锁定 `(12, 0.90)`；2）跑前冻结任务表、场景表、StackCube 主端点与 Holm–Rüger FWER 规则；3）主动纳入对高分位数最不利的 **HalfCheetah** 并在主文披露全部评测场景（含负值）。 | — |
| **R3** | **弃用 PickCube 改选 StackCube + `success_occupancy` 涉嫌事后换指标** | 中高 | 1）正面报告 P2a PickCube 全部数据（证明 `success_once`/`success_at_end` 在 97.5%–100% 全面饱和，无法区分任何年龄规则）；2）在运行 StackCube 前白纸黑字锁定 `mean_success_occupancy` 为主端点；3）每张 StackCube 表均**并列报告 `success_at_end` 与 `success_once`** 接受检验。 | — |
| **R4** | **IQL（动作平均）与 DP（状态平均 + 8 步动作块 + `max_delay=8, τ_legacy=24`）机制不对称** | 中高 | 1）明确说明单一年龄规则（`upper_quantile`、`in_order_age`、`oracle`）在两条路径上均**消除跨年龄混叠**，仅保留单一年龄下的 5 成员动力学集成；2）StackCube 旧基线公平采用其自身 v1 的 `full_hazard(τ=24)`；3）在论文讨论段明确剖析 8 步动作块对年龄误差敏感度的缓冲效应。 | — |
| **R5** | **实测 trace 的 `0.5×RTT` 近似、截断至 32 与 `x4` 缩放合理性** | 中 | 1）在 E5 跑前输出 5 条 trace 的精确统计审计表（含 `delay=0` 与 `delay=32` 截断/中断占比）；2）将 `native/x2/x4` 物理诠释为 `20/40/80 Hz` 控制频率；3）确保 `native`（无缩放）结果作为必报主行。 | 在局限性中说明未建模非对称上下行时延与真实时钟抖动。 |
| **R6** | **在线推理耗时未注入环境闭环 + 跨会话硬件漂移** | 中 | 1）所有 E4/E5 保持 Tesla T4 同卡分层，并在每批启动前执行与 E2/E3 同款的 20 回合逐位预检（校验 `git_commit`、依赖版本、输入 SHA-256）；2）在 Walker2d seed 101 与 StackCube seed 101 开启 `measure_controller_timing: true`（T8b），实测 `upper_quantile(12, 0.90)` 相对 `in_order_age` 与 `full_hazard` 的同步控制步耗时（单一年龄 $k_\alpha \le K$ 计算量 $\le$ `in_order_age`）。 | 沿用 `docs/CADR.pdf` §5.2 & §6 声明闭环控制步未计入推理时延，并将异步重规划列为后续工作。 |

---

## 建议方案（供第 1 轮审议与定稿）

### 1. 任务与场景总表

| 阶段 | 任务 | 策略 / 端点 | 种子（全部冻结） | 场景集合 | 回合/seed | 新增/复用 |
|---|---|---|---|---|---:|---|
| **E4-锚点** | **Hopper** | IQL / 原始回报 | 5（101–105；103–105 留出） | 全部 12 合成场景 | 20 | **完全复用**（P2a+E2+E3） |
| **E4-主1** | **Walker2d** | IQL / 原始回报 | 5（101–105） | **6 场景**：`clean_delay_0`、`fixed_delay_8` + 4 重点（`drifting`、`markov`、`ood_support`、`ood_changepoint`） | 20 | 全新（T4） |
| **E4-边界** | **HalfCheetah** | IQL / 原始回报 | 5（101–105） | **5 场景**：`clean_delay_0` + 4 重点（`drifting`、`markov`、`ood_support`、`ood_changepoint`） | 20 | 全新（T4） |
| **E4-主2** | **StackCube** | DP（`act_horizon=8`）/ 主：`mean_success_occupancy`；次：`success_at_end`、`success_once` | 5（101–105） | **5 场景**：`clean_delay_0`（门控仅跑 `direct`+`uq`）、`fixed_delay_4` + 3 重点（`markov`、`ood_changepoint`、`ood_drifting`） | 10 | 全新（T4） |
| **E5-外推** | **Hopper（实测网络）** | IQL / 原始回报 | 5（101–105） | **10 场景**：5 条 trace（3×5G + 2×WiFi）× `{native (20 Hz), x4 (80 Hz)}` + 跑前 CSV 统计审计 | 20 | 全新（T4） |

*(注：PickCube 引用 P2a 归档作饱和说明；Adroit 4 任务与 PegInsertionSide 不纳入本轮。)*

### 2. 方法总表（零重调参锁定）

| 方法标签 | 配置要点 | Walker2d | HalfCheetah | StackCube | Hopper E5 | 角色 |
|---|---|---|---|---|---|---|
| `direct` | 直接延迟观测 | 6 场景 | 5 场景 | 5 场景 | 10 场景 | 无补偿下界 + 无时延参照 |
| `full_hazard(legacy)` | 风险率后验平均；MuJoCo/E5 `τ=48`，StackCube `τ=24` | 6 场景 | 5 场景 | 4 时延场景 | 10 场景 | 修正后的旧范式基线（E4-H2） |
| `in_order_age` | 按顺序到达单一年龄（$\alpha=1.0$ 特例） | 6 场景 | 5 场景 | 4 时延场景 | 10 场景 | 零参数强基线（E4-H1） |
| **`upper_quantile(12, 0.90)`** | **锁定规则：`τ=12, α=0.90`，零重调参** | **6 场景** | **5 场景** | **5 场景** | **10 场景** | **主方法（含 `clean_delay_0` 逐位门控）** |
| `cadr_oracle_age` | 特权真实年龄单一年龄 rollout | 6 场景 | 5 场景 | 4 时延场景 | 10 场景 | 模型上界参照 |

### 3. 预注册假设总表

| 假设 | 地位与水平 | 判定规则 |
|---|---|---|
| **E4-H1** | **唯一确证性主假设**，强意义 $\text{FWER} \le 0.05$（Holm–Rüger） | 1）**无害门控**：Walker2d 全部 6 场景无 95% 区间上界 $< -\max(100, 0.03\bar{R}_{\text{clean}})$，StackCube 全部 5 场景 `mean_success_occupancy` 无 95% 区间上界 $< -3.0\ \text{pp}$，两任务 `clean_delay_0` 逐位一致；<br>2）**Holm–Rüger 优效**：对 `upper_quantile(12, 0.90) − in_order_age`，第 1 步在双侧 **97.5%** 区间下界 $> 0$ 检验 Walker2d（4 重点取 $\ge 2$）与 StackCube（3 重点取 $\ge 2$），至少 1 任务通过即确证跨任务泛化（全局误拒 $\le 0.04375 < 0.05$）；若第 1 步通过，第 2 步以双侧 **95%** 区间检验另一任务。 |
| **E4-H2** | 预注册次要假设，按任务水平 0.05 | `upper_quantile(12, 0.90) − full_hazard(legacy)`：Walker2d $\ge 3/4$ 重点场景 95% 区间下界 $> 0$；StackCube $\ge 2/3$ 重点场景 `mean_success_occupancy` 95% 区间下界 $> 0$。 |
| **E4-H3** | 预注册次要/机制边界检验（HalfCheetah） | 1）无场景上界 $< -\max(100, 0.03\bar{R}_{\text{clean}})$ 且 $\ge 3/4$ 重点场景显著优于 `direct`；2）报告 4 重点场景上相对 `in_order_age`、`full_hazard(48)` 与 `cadr_oracle_age` 的差值，验证无摔倒悬崖对不对称增益的边界效应。 |
| **E5** | 独立预注册外推检验（Hopper 实测 trace，水平 0.05） | 在 `native` 与 `x4` 的 5-trace 等权均值上：显著优于 `direct`；全部 10 场景无相对 `in_order_age` 上界 $< -100$；`x4` 上 5-trace 均值显著优于 `full_hazard(48)`（95% 区间下界 $> 0$）。 |

### 4. Tesla T4 GPU 时间预算估算

所有估算均直接基于 `results/revision/T6/timing.csv` 在 Tesla T4 上的同步实测耗时（含约 10% 环境步进与 I/O 余量，属于保守上界）：
- **MuJoCo IQL 参考基数**：由 `timing.csv`（Hopper seed 101 `in_order_age`/`full_hazard` lines 26–73）可得各场景满 20,000 步耗时：`clean` ≈ 0.4 min、`fixed_8` ≈ 3.7 min、`markov` ≈ 1.3 min、`drifting` ≈ 1.3 min、`ood_support_shift` ≈ 4.9 min、`ood_changepoint` ≈ 3.2 min；`direct` 全套 ≈ 1.5–2.0 min/seed。
- **StackCube DP 参考基数**：由 `timing.csv`（PickCube lines 554–661，`p95_ms ≈ 750 ms`/次扩散重规划）推算：StackCube 200 步需 25 次重规划（`18.75 s` 扩散 + `~1 s` 动力学 + `~2.5 s` PhysX ≈ `22 s/回合`），10 回合/场景 ≈ `3.67 min`（`0.061 h`），且 `direct` 与 CADR 耗时几乎相同。
- **Hopper E5 参考基数**：`native`（平均步时 ~2.0 ms）5 条 trace ≈ 2.7 min，`x4`（平均步时 ~6.8 ms）5 条 trace ≈ 7.9 min，合计 10 场景 ≈ `10.6 min ≈ 0.18 h` / (CADR 方法, seed) `[推测：实测 trace 平均时延短于固定 16 步，实际均值以跑前 CSV 审计为准]`。

| 模块 | 新增回合数 | 单 `(方法, seed)` 估算 | 合计估算（Tesla T4 小时） |
|---|---:|---:|---:|
| **Hopper 合成（复用）** | 0 | — | **0.00 h** |
| **Walker2d（6 场景 × 5 seed × 5 方法 × 20 回合）** | 3,000 | CADR ≈ 0.225 h；direct ≈ 0.03 h | **4.65 h** |
| **HalfCheetah（5 场景 × 5 seed × 5 方法 × 20 回合）** | 2,500 | CADR ≈ 0.21 h；direct ≈ 0.03 h | **4.35 h** |
| **StackCube（4 场景×5 方法 + clean×2 方法，5 seed × 10 回合）** | 1,100 | 每 10 回合场景 ≈ 0.061 h | **6.72 h** |
| **Hopper E5（10 场景 × 5 seed × 5 方法 × 20 回合）** | 5,000 | CADR ≈ 0.18 h；direct ≈ 0.03 h | **3.75 h** |
| **会话预检 + 缓冲（每阶段 20 回合逐位校验）** | ~80 | — | **0.35 h** |
| **总计** | **11,680** | — | **≈ 19.8 h（保守上界；实际未开全量 CUDA 同步预计 16.5–18.5 h）** |

**如预算更紧或实际运行更快时的弹性开关（供 Claude 审议确认）**：
- **若需留更大时间安全垫（将保守上界压至 ~18.8 h 以下）**：可将 HalfCheetah 减为 4 方法（省去 `cadr_oracle_age`，省 `1.05 h`，总保守上界降至 `18.8 h`）；若同时将 Hopper E5 精简为仅 4 方法（省去 `cadr_oracle_age`，再省 `0.90 h`），保守上界可进一步压至 `17.9 h`；
- **若实际运行快于保守估算（剩余 $\ge 2\text{ h}$）**：优先补跑 **Hopper E5 `x2 (40 Hz)`**（`+1.6 h`，凑齐完整 15 场景与 v1 Table 3 逐项对齐）；若仍有 $\ge 4\text{ h}$ 余量，再补 **Walker2d E5 `{native, x4}`**。

### 5. 待与 Claude 重点确认的分歧候选点

1. **StackCube 采样配比**：`5 seed × 10 回合`（6.7 h，与 v1 ManiSkill real-network 配置一致，5 种子 bootstrap 更稳）vs `3 seed × 20 回合`（8.0 h，单种子回合更多但 3 种子 bootstrap 偏宽），倾向哪种？
2. **HalfCheetah 角色定位**：是否同意将 HalfCheetah 设为 E4-H3 机制边界检验（不放入 E4-H1 的优效分子，避免因无摔倒悬崖导致主假设误判），还是希望将其一并纳入 E4-H1？
3. **E5 缩放集合**：在 15–20 T4 小时内，是否同意先跑 Hopper 5 条 trace 的 `{native (20 Hz), x4 (80 Hz)}`（10 场景，3.75 h），将 `x2` 与 Walker2d trace 列为顺延项？
