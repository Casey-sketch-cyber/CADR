# Gemini 对 E2/E3 方案的独立审查（第 1 轮，2026-12-02）

> 本审查依据 `docs/revision/GEMINI_E2E3_BRIEF.md` 撰写，基于仓库已有数据（`results/revision/E1/`、`results/revision/T6/`、`results/revision/P2b1/`）、源码（`src/dt_corl_delay/delay_belief.py`、`scripts/revision/prepare_e2.py`、`scripts/revision/aggregate_e2.py`、`scripts/revision/run_e2.py`、`scripts/revision/aggregate_t6.py`、`scripts/revision/estimator_lag_sweep.py`）与 Claude 的审核记录（`notes/gemini_analysis_review.md`、`notes/E1_review.md`）逐条给出意见。**不改代码，不跑 GPU。**
>
> 约定：凡仓库数据或代码可直接验证的结论，均注明出处；尚未经实验验证的预判，标注 **`[推测]`**。

---

## 审查立场总览

| 问题 | 立场 | 核心结论一句话 |
|---|---|---|
| **Q1 E2 网格** | **修改** | 建议改为 **$\tau \in \{12, 24, 48\} \times \alpha \in \{0.60, 0.75, 0.90\}$**（仍是 9 组、零新增算力）：去掉与 `in_order_age` 近退化的 `0.95`、补入 `0.60`；去掉在 `fixed_delay_16` 上因 `prior_strength=2.0` 导致先验反超精确 ACK 的 `τ=8`、补入几何中点 `τ=24`。 |
| **Q2 可行性过滤（E2-a）** | **修改** | 反对在 2 个 seed 上用“任一场景 95% 区间上界 < 0”作硬过滤（对固定时延极小方差噪声过度敏感、对大方差掉分反而失明）；建议改为**确定性实用非劣容差**（如 12 场景中任一场景 2-seed 配对均值 $< -100$，约无时延回报的 3%），且全部不可行时改用**最差场景最大化（maximin）**作退路，而非退回无约束 4 场景均值。 |
| **Q3 选择指标** | **同意（保持原样）** | 维持 4 个重点场景原始回报配对差的等权均值。4 场景同属 Hopper 且 `oracle − in_order` 空间已在 1.7×–1.9× 的同一量级，无需引入特权 oracle 作归一化权重，也不宜用 maximin 替代主排序指标。 |
| **Q4 E3 假设** | **修改** | H1/H2/H3 骨架很好，但需修补三处硬伤：(1) 3-seed 层次 bootstrap 单最差 seed 占 $(1/3)^3 = 3.70\% > 2.5\%$，H1 第二条全 12 场景 `< 0` 门控在固定时延上易误杀，应加非劣容差；(2) H2 把 $\tau$ 与 `upper_quantile` 混在一起，建议在 E3 补跑 `full_hazard(τ*)`（仅 +27 min）做干净的 2×2 拆解；(3) 按 Rüger (1978) 不等式，H1 第一条“$\ge 2/4$ 在单侧 0.025 通过”天然控制任意相关性下的全局 FWER $\le 0.05$，**无需**再做压垮 3-seed 功效的 Bonferroni 校正。 |
| **Q5 M4 降级后的廉价诊断** | **补充方案（D-M4′）** | 用约 **3–5 分钟 T4 GPU**，在 seed 101/102 的 `clean_delay_0`、`fixed_delay_8`（oracle）与 `fixed_delay_16`（oracle）各 20 回合上记录真实轨迹，对比**全窗口 vs 摔倒前 32 步窗口**的开环 MSE 及动作偏差 $\|\pi_\phi(\hat{s}_t^{\text{oracle}})-\pi_\phi(s_t^{\text{true}})\|_2$，一步区分“分布外状态误差爆炸”与“策略/动力学对微小误差的混沌放大”。 |
| **Q6 其他风险** | **列出 4 项必须提前补齐的风险** | 最紧急的一项：**`run_e2.py` 缺少与 P2a 归档逐位比对的会话预检**（P2b-1 与 E3 都有，唯有 E2 漏了，补跑仅需 ~15 秒）。 |

---

## Q1：E2 网格（立场：**修改**）

现方案为 $\tau \in \{8, 12, 48\} \times \alpha \in \{0.75, 0.90, 0.95\}$（`scripts/revision/prepare_e2.py` 第 25–26 行）。建议改为 **$\tau \in \{12, 24, 48\} \times \alpha \in \{0.60, 0.75, 0.90\}$**，总配置数仍为 $3\times 3 = 9$ 组（不增加 GPU 时长）。

### 1.1 关于 $\alpha$：**去掉 0.95，加入 0.60（不加 0.50）**

1. **经验最优分位数落在 $[0.68, 0.85]$，重心偏 `0.75` 及略下方，而非 `0.95`**：
   - 按分段线性非对称损失下的最优分位数公式 $\alpha^* = c_{\text{under}} / (c_{\text{under}} + c_{\text{over}})$（Gneiting, 2011, *Int. J. Forecasting* 27(2), 197–207, DOI: `10.1016/j.ijforecast.2009.12.015`），用已测得的 1 步偏移损失直接估算：
     - `fixed_delay_2`（`results/revision/E1/offset_summary/absolute.csv` 对比 P2a seed 101/102 `cadr_oracle_age` 3575.5，`results/revision/T6/paired_hopper.csv` 第 66 行）：$-1$ 损失约 $2263$，$+1$ 损失约 $527$ $\implies \alpha^* \approx 2263/(2263+527) = \mathbf{0.81}$；
     - `drifting_to_long_delay`（E1 对比 P2a seed 101/102 oracle 3619.1，`paired_hopper.csv` 第 240、246 行）：$-1$ 损失约 $1891$（且有 52.6% 步被截断回 0），$+1$ 损失约 $510$ $\implies \alpha^* \ge \mathbf{0.79}$；
     - `fixed_delay_4`（`results/revision/P2b1/paired.csv` 第 5–6 行）：$-1$ 损失 $2355$，$+1$ 损失 $1114$ $\implies \alpha^* \approx \mathbf{0.68}$；
     - `markov_switching`（`P2b1/paired.csv` 第 17–18 行）：$-1$ 损失 $1880$（46.7% 截断），$+1$ 损失 $637$ $\implies \alpha^* \ge \mathbf{0.75}$。
   - 同时，E1 证明偏旧 2 步代价已极高（`fixed_delay_2` 上 $+2$ 跌至 `949.5`，`drifting` 上 $+2$ 跌至 `2084.8`），且 Claude 的 CPU 扫描（`notes/gemini_analysis_review.md` §2）显示 $\alpha=0.90$ 在全部场景平均已偏旧 `+0.17` 至 `+1.07` 步。
2. **为什么要去掉 `0.95`**：
   - 在离散分布 + 弱指数先验 $q_0(d) \propto \exp(-d/10.67)$（`prior_strength=2.0`）下，当 $\tau=12$ 时先验占总权重约 $2.0/(12.5+2.0) = 13.8\%$。在 `ood_support_shift`（`{8, 12, 16}`）上当可行上界 $K=11$ 时，空白间隔 `{9,10,11}` 上残留的先验占比很容易接近或超过 $1-0.95 = 0.05$，导致 **`α=0.95` 仅仅因为先验尾泄漏就跳到最老年龄 $K$，近乎退化为 `in_order_age`（$\alpha=1$）**，既失去超越 `in_order_age` 的空间，又在 `iid`/`drifting` 上触发偏旧惩罚。
3. **为什么加入 `0.60` 而不加 `0.50`**：
   - 看 `ood_support_shift`（支撑 `{8, 12, 16}`，概率 `[0.20, 0.45, 0.35]`，`configs/generated_formal_v1_hopper_cadr_seed101.json` 第 175–186 行）：当 $K=16$ 时，理论 CDF 为 `[0.20, 0.65, 1.00]`。
     - **现网格 `{0.75, 0.90, 0.95}` 在 $K=16$ 时全部选 `16`**（与 `in_order_age` 无异）；
     - **加入 `α=0.60`** 后，在 $K=16$ 时选 `12`（即 MAP，命中率 0.45，而 P2a 中 `ack_map_hazard` 在该场景 101/102 上拿了 **2082.4**，高出 `in_order_age` 约 +457！），而在 `markov` / `iid` 上又保留了一定偏旧倾向（高于对称中位数 `0.50`）。
   - 不加 `0.50` 的理由：`0.50` 在语义上是完全对称的中位数（违背 M2 非对称结论），且在 `iid`（`[0.65, 0.25, 0.10]`）上当 $K=2$ 时会和 MAP 一样选 0，在 `markov` 上容易复现 `ack_map_hazard` 的低估掉分（1760.4 vs `in_order_age` ~2976）。

### 1.2 关于 $\tau$：**建议将 `{8, 12, 48}` 改为 `{12, 24, 48}`（揭示一个被忽略的 $\tau=8$ 长时延数值陷阱）**

查看 `src/dt_corl_delay/delay_belief.py` 第 262–276 行：
- 历史记录按生成步距今的年龄 $a = t - g$ 衰减，权重 $w = \exp(-a/\tau)$，而先验强度固定为 `prior_strength = 2.0`。
- **关键算术核查（长时延下精确 ACK 权重坍塌）**：
  - 在 `fixed_delay_16` 中，最新一条已揭示的精确 ACK 对应生成步 $g = t - 17$（$a \ge 17$）。
  - 当 **$\tau = 8$** 时，窗口内**全部 111 条精确 ACK 的总权重之和**仅为：
    $$\sum_{a=17}^{127} e^{-a/8} \approx \frac{e^{-17/8}}{1 - e^{-1/8}} \approx \mathbf{1.01},$$
    **竟然只有固定先验权重 `2.0` 的一半！**（且在 `fixed_delay_8` 中，$a \ge 9$ 的全部精确 ACK 总权重也仅约 `2.76`，先验占比高得惊人；在 `ood_support_shift` `{8,12,16}` 中，时延 8 的包权重 $e^{-9/8}=0.325$ 是时延 16 的包权重 $e^{-17/8}=0.119$ 的 **2.7 倍**，仅因为短包到得早就被大幅高权，叠加总占比近 19% 的短时延指数先验 $q_0$，会让估计分布严重偏向短时延！）。
  - `estimator_lag_sweep.py`（`notes/gemini_analysis_review.md` §2）没有把 `fixed_delay_16` 纳入 CPU 扫描，因此未暴露这一问题；而 **在已扫描的 4 个场景上，$\tau=12$ 的表现已与 $\tau=8$ 几乎持平**（`ood_changepoint` 命中率 `0.67–0.69` vs `0.72`，`markov` 均为 `0.77`，`iid` `0.87` vs `0.86`），同时在 `fixed_delay_16` 上精确 ACK 总权重回升至 $\approx 3.04 > 2.0$。
- **因此建议**：将 $\tau$ 网格改为等比序列 **`{12, 24, 48}`**（$1\times, 2\times, 4\times$；其中 `24` 恰好也是 PickCube 原配置值，`configs/generated_formal_v1_pickcube_synthetic_seed101.json` 第 38 行），既填补了 12 与 48 之间过宽的空白，又避免了 $\tau=8$ 在 `fixed_delay_16` 上的先验反客为主。*(若 Claude 仍倾向保留 $\tau=8$，建议在定稿前先花 5 秒用 CPU 跑一下 `estimator_lag_sweep.py` 在 `fixed_delay_8` / `fixed_delay_16` 上的输出再拍板。)*

---

## Q2：可行性过滤 E2-a（立场：**修改**）

Claude 在 `docs/revision/notes/E1_review.md` 末节提出：对 12 个场景逐一计算 seed 101/102 的 95% 配对层次 bootstrap 区间，任一场景区间上界 $< 0$ 即排除该组合；全部被排除时退回原规则（4 场景均值第一名）。

### 2.1 为什么 2-seed 层次 bootstrap 区间 `< 0` 不适合作为 E2 硬过滤？

查看 `scripts/revision/aggregate_t6.py` 第 275–287 行：当 `n_seeds = 2` 时，每次层次重采样以 `25%` 抽 `(101, 101)`、`50%` 抽 `(101, 102)`、`25%` 抽 `(102, 102)`。这会引发**双向统计病态**：

1. **假阳性误杀（对固定时延极小方差抖动过度敏感）**：
   - 在 `fixed_delay_1/2/4/8/16` 这 5 个固定时延场景中，`in_order_age` 与 `cadr_oracle_age` **逐位相等**（零误差上界）。任何统计估计方法在开局前几步（ACK 尚未积累充分时）只要与 `in_order_age` 有 1–2 步差异，就可能在 2 个 seed 上产生极小但方差很窄的负差（例如 `-40` 分，仅占无时延回报 `3483` 的 1.1%，类似 P2a 中 `fixed_delay_1` 上 `full_hazard − full_legacy = -110.7 [-264.0, -3.8]`，`paired_hopper.csv` 第 28 行）。
   - 同时检验 $12\text{ 场景} \times 9\text{ 组合} = 108$ 条区间时，极易出现“某优秀组合在 `ood_support_shift` 赢 +400，却因 `fixed_delay_1` 上 `-35 [-65, -5]` 被一票否决”的反直觉淘汰。
2. **假阴性漏放（两 seed 方向不一致时区间极宽）**：
   - 若某组合在某场景 `seed101 = -600, seed102 = +30`（均值 **−285**，实质性严重退化），因 25% 抽样全来自 `seed102`，97.5% 分位点轻松越过 0，**反而通过了过滤**！
3. **退路设计存在漏洞**：
   - 若 9 组全部被 12 场景严格 `< 0` 门控刷掉，现方案“退回原规则（无约束 4 场景均值第一名）”等于**把可行性保护完全撤掉**——可能选出一个在 `fixed_delay_8` 暴跌 −800 的激进组合，而淘汰一个仅在 `fixed_delay_1` 差 −30 的稳健组合。

### 2.2 建议修改方案

1. **过滤规则改为确定性的实用非劣容差（Practical Non-Inferiority Margin）**：
   - 对 12 个场景中任一场景 $s$，计算 seed 101/102 的等权配对均值差 $\bar{\Delta}_s = \text{mean}(\text{candidate}_s - \text{in\_order}_s)$；
   - **过滤条件**：若存在任一场景满足 $\bar{\Delta}_s < -\delta$，则该 $(\tau, \alpha)$ 不可行。
   - **$\delta$ 的取值（预注册锁定）**：建议 **$\delta = 100$ 原始回报**（约为 Hopper 5-seed 无时延回报 `3482.75` 的 **2.9%**，也小于 `fixed_delay_1` 上单回合混沌波动的典型尺度；若偏好两重保险，也可用联合条件 `mean < -100 且 ci95_high < 0`，但纯确定性 `mean < -100` 更简洁、无 2-seed bootstrap 畸变，且能拦住上面提到的 `(-600, +30)` 漏网之鱼）。
2. **全军覆没时的退路改为“最小化最坏伤害（maximin）”**：
   - 若 9 组全部不可行，不退回无约束 4 场景均值，而是按 **12 场景最差配对均值 $\min_{s \in 12} \bar{\Delta}_s$ 从大到小排序**（即选对最差场景伤害最小者，精确同分时再用 4 场景均值、再大 $\alpha$、大 $\tau$ 打破），并在 `selection.json` 中标记 `feasible_count: 0` 与 `fallback_used: "maximin_12_scenarios"`，同时保留过滤前/后的完整排名。

---

## Q3：选择指标（立场：**同意，保持原方案**）

现方案在 4 个重点场景（`drifting_to_long_delay`、`markov_switching`、`ood_support_shift`、`ood_changepoint`）上取原始回报配对差的等权均值（`scripts/revision/aggregate_e2.py` 第 179–188 行）。

### 理由（含仓库数据核查）

1. **不需要除以 `oracle − in_order` 归一化**：
   - 从 `results/revision/T6/absolute_hopper.csv`（5 seed）与 `paired_hopper.csv`（seed 101/102）核算出 4 个重点场景的可改进空间（`cadr_oracle_age − in_order_age`）：

| 重点场景 | 5-seed `oracle − in_order` | seed 101/102 `oracle − in_order` |
|---|---:|---:|
| `drifting_to_long_delay` | +639.2 | +738.5 |
| `markov_switching` | +545.9 | +573.5 |
| `ood_support_shift` | +772.6 | +1083.4 |
| `ood_changepoint` | +908.0 | +1120.3 |

   - 可见四者同属 Hopper、同量纲，且可改进空间本身就在 **1.7×–1.9× 的同一数量级**内，不存在某一个场景量级大 10 倍主导均值的失衡问题。
   - 更重要的是，**用 `oracle − in_order` 做加权分母会把特权信息（oracle）间接引入超参选择目标**，容易遭审稿人质疑“选参泄漏特权信息”；且一旦某场景分母偏小，比值指标会放大方差。
2. **不应把主排序指标换成“4 场景最差值”**：
   - 仅在 2 个 seed 上用 `min` 做主排序噪声极大，且会系统性偏好最接近 `in_order_age`（$\Delta \approx 0$）的保守参数，错失在 `ood_support_shift` 与 `drifting` 上的主要增益。
   - **分工最合理的结构是**：Q2 的 12 场景可行性过滤负责兜底“不伤害任何场景”，Q3 的 4 场景等权原始回报均值负责最大化平均收益。保留 `aggregate_e2.py` 的精确 `Fraction` 排序实现即可。

---

## Q4：E3 假设（立场：**修改**）

现 E3 假设见 `docs/revision/README.md` 第 63–69 行（留出 seed 103/104/105）：
- **H1（主）**：`规则 − in_order_age` 在 4 个重点场景中至少 2 个的区间下界 > 0，且全 12 场景无区间上界 < 0；
- **H2（次）**：`规则 − full_hazard` 在 4 个重点场景中至少 3 个的区间下界 > 0；
- **H3（次，M1）**：`ack_map_hazard − full_hazard` 合并 5 seed 后，在 `fixed_delay_8` 和 `ood_support_shift` 上区间下界 > 0。

### 4.1 严谨性与 3-seed 统计功效审查

1. **H1 的 3-seed 层次 bootstrap 数学瓶颈**：
   - 在 `n_seeds = 3`（103/104/105）时，层次重采样连续 3 次抽中同一个最差 seed 的概率为 $(1/3)^3 = 1/27 = \mathbf{3.70\%} > 2.5\%$。
   - **直接后果**：
     - 对 H1 第一条（区间下界 $> 0$）：这天然要求**全部 3 个留出 seed 自身都必须稳健为正**（只要任意 1 个 seed 的均值接近 0，2.5% 分位点就会落入负值）。这很严格，作为主假设的阳性门槛可以接受（不会假阳性），但论文中应明确说明 3-seed 层次 bootstrap 的极度保守性，并**同时报告 5-seed 合并区间（注明 101/102 用于选参）**作描述补充。
     - 对 H1 第二条（全 12 场景无区间上界 $< 0$）：**此处过严且不合理**。因为 5 个固定时延场景中 `in_order_age == oracle`，任何统计估计器在开局都可能有几十点的微小差距；若 3 个 seed 碰巧分别为 `-25, -30, -40`，区间上界 $< 0$ 会直接枪毙整个 H1，即使主场景大赢 +500！
   - **建议修改 H1 第二条**：与 Q2 保持同一口径，改为**实用非劣门控**——“全部 12 个场景中没有区间上界 $< -\delta$（$\delta = 100$，约无时延回报的 3%）的场景”，同时仍完整报告全部 12 场景的原始点估计与 95% 区间（不隐藏任何微弱负差）。
2. **H2 存在机制混杂（$\tau^*$ 与 `upper_quantile` 绑定）**：
   - 若 E2 选中 $\tau^* = 12$（或 24），则 E3 中 `upper_quantile(τ*, α*) − full_hazard(τ=48)` 同时改了**遗忘时间 $\tau$** 和 **决策规则（动作平均 $\to$ 单年龄上分位数）**。
   - 审稿人必问：“H2 通过，究竟是因为去掉了动作平均、加快了遗忘，还是因为上分位数？”
   - **低成本修补（强烈建议）**：若 $\tau^* \ne 48$，在 E3 中增跑 **`full_hazard(τ*)`** 和 **`ack_map_hazard(τ*)`**（留出 3 seed 各 27 min，共 ~0.9 h，或至少补 `ack_map_hazard(τ*)` 仅 +27 min），并把 H2 细化为清晰的递进验证：
     - **H2a（总体修复，保留原 H2）**：`upper_quantile(τ*, α*) − full_hazard(τ=48)` 在 $\ge 3/4$ 重点场景区间下界 $> 0$；
     - **H2b（机制拆解，描述性或次假设）**：报告 `full_hazard(τ=48) → full_hazard(τ*) → ack_map_hazard(τ*) → upper_quantile(τ*, α*)` 的四阶留出瀑布表，把 M3、M1、M2 在留出 seed 上的边际贡献彻底剥离！
3. **H3（M1）**：**同意**。合并 5 seed（$(1/5)^5 = 0.032\%$）统计功效健康，且同在 $\tau=48$ 下单变量隔离动作平均失真，非常干净。

### 4.2 是否需要多重比较校正？

- **结论：H1 第一条与 H2/H3 内部不需要做 Bonferroni 校正，理由有严格数学依据；跨假设层建议采用固定顺序检验（fixed-sequence gatekeeping）并附报 Holm–Bonferroni 校正结果。**
  1. **H1 第一条的精确分布无关 FWER 上界（Rüger, 1978）**：
     - 设 4 个重点场景的单项单侧检验水平均为 $\alpha_0 = 0.025$（对应 95% 双侧置信区间下界 $> 0$），记零假设下通过的场景数 $N = \sum_{i=1}^4 \mathbf{1}[p_i \le \alpha_0]$。
     - 由马尔可夫不等式 / Rüger 不等式（Rüger, B., 1978, *Metrika*, 25(1), 171–178）：**即使 4 个场景间存在任意相关性**，
       $$\mathbb{P}(N \ge 2) \le \frac{\mathbb{E}[N]}{2} = \frac{4 \alpha_0}{2} = 2 \times 0.025 = \mathbf{0.05}.$$
     - 同理，H2 要求 $\ge 3/4$ 场景通过，任意相关性下 $\mathbb{P}(N \ge 3) \le \frac{4 \times 0.025}{3} = \mathbf{0.033} < 0.05$；H3 要求 2/2 场景全部通过（交集检验，intersection-union test），本身就是水平 $\le 0.025$ 的保保守检验！
     - 反之，若强行对 4 场景做 Bonferroni（单项水平 $0.00625$，对应 98.75% CI），在 `n_seeds = 3` 下因单最差 seed 占 $3.70\% > 0.625\%$，区间会彻底退化失去检验能力。
  2. **跨 H1 / H2 / H3 三个假设簇**：只需预注册固定检验顺序（H1 $\to$ H2 $\to$ H3，或报告各单项的 Holm 校正结果，Holm, 1979, *Scand. J. Stat.*, 6(2), 65–70），既满足期刊统计规范，又不无谓牺牲 3-seed 功效。

### 4.3 如果 H1 失败，论文还剩什么可写？（对 *Applied Intelligence* 的诚实评估）

- **还能写什么**：
  1. **理论修正**：修复原稿 Eq. (9)/(10) 的条件风险率后验及望远镜化简 $p_t(k)\propto q_t(k)\mathbf{1}[k\le K]$（TV 从 0.33–0.66 降至 ~0）；
  2. **机制发现**：实证拆解“精准年龄推断反而损害闭环控制”的四重图谱（M1 动作平均失真 H3、M2 去混杂非对称代价与地板边界 E1+P2b-1、M3 窗口惯性 D-M3a+E2/E3、M4′ 分布外状态误差）；
  3. **建设性修复（H2）**：证明单年龄快遗忘上分位数决策修复了标准后验平均的严重掉分，并将零统计的 `in_order_age` 统一为 $\alpha=1$ 特例，明确给出“何时只需 `in_order_age`、何时统计分布有增益”的实用决策边界。
- **诚实风险提示**：对于 **Applied Intelligence** 这类偏重方法与应用收益的三区期刊，如果新方法在**所有**场景上都无法胜过 3 行代码的 `in_order_age`，审稿人很容易追问“那实际部署直接用 `in_order_age` 不就行了，为何需要在线估计器？”。因此：
  - 若 H1 未达“$\ge 2/4$ 场景严格胜过”，但新规则在**宽间隔长时延场景（`ood_support_shift`）或漂移场景（`drifting`）上仍明确胜过 `in_order_age`**，且在后续 **Walker2d / HalfCheetah / StackCube** 上复现出清晰的任务/分布边界（例如宽支撑分布时 $\alpha<1$ 显著胜出、紧支撑/快切换时 $\alpha\to 1$ 最优），论文依然非常有竞争力；
  - 若连 `ood_support_shift` 都不占优，则需如实转向“强基线剖析 + 为何 $\ell=1$ 协议下无统计启发式逼近上界”的实证分析论文定位，并在后续跨任务实验中检验更大随机延迟抖动（如实测 5G/WiFi 长尾 trace）下统计信息是否显现优势。

---

## Q5：M4 降级后的廉价诊断方案（D-M4′）

E1 的 D-M4（`results/revision/E1/dynamics/dynamics_horizon_mse.csv`）显示：在干净 Minari `hopper/medium-v0` 数据的 61,819 个 16 步窗口上，集成状态均值的归一化 MSE 仅从 1 步 `0.000286` 线性增至 8 步 `0.001687`（RMSE $\approx 0.041\sigma$）和 16 步 `0.006024`（RMSE $\approx 0.078\sigma$），但单成员平均 MSE 在 16 步达 `0.013636`（集成认知方差占单成员 MSE 的 **55.8%**）。

然而，`clean_direct − cadr_oracle_age` 在 `fixed_delay_8` 为 **+845.9**、在 `fixed_delay_16` 为 **+2084.2**（`results/revision/T6/paired_hopper.csv` 第 111、137 行）。这里存在**三个可分离的候选原因**，必须一起测才能下结论：
1. **R1（训练集重叠 / 在策略偏移）**：D-M4 测的是 `medium-v0` 离线训练集本身（回报偏低），而冻结 IQL 在 `clean_delay_0` 跑出的高回报轨迹（~3483）本身就已偏离 `medium-v0`；
2. **R2（时延闭环诱导的 OOD 状态误差爆炸）**：在 `fixed_delay_8/16` 下，闭环控制把 Hopper 推入离线数据未覆盖的姿态区（特别是摔倒前的几十步），导致动力学误差陡增；
3. **R3（策略与混沌动力学对微小状态误差的放大）**：即便动力学预测误差在摔倒前仍不大（如 ~0.08–0.15$\sigma$），IQL 策略在高频不稳定步态上对微小状态扰动产生的动作偏差 $\|\pi_\phi(\hat{s}_t) - \pi_\phi(s_t)\|_2$ 就足以触发早期摔倒（类似 T0b 的浮点舍入放大效应）。

### 廉价诊断方案：D-M4′（零重训，复用 `score_windows`）

- **范围**：Hopper seed 101 和 102（不碰留出 seed 103–105），复用 P2a 的 20 回合评测种子，仅跑 **3 组条件**（共 $2 \times 3 \times 20 = 120$ 回合）：
  1. `clean_delay_0` × `direct`（作为“高回报干净在策略轨迹”基准，与 Minari 训练集对照）；
  2. `fixed_delay_8` × `cadr_oracle_age`；
  3. `fixed_delay_16` × `cadr_oracle_age`。
- **在每回合中轻量记录**：真实状态序列 $s_{0:T}$、实际执行动作 $a_{0:T-1}$、以及每步 oracle 重建状态 $\hat{s}_t^{\text{oracle},m}$ 与动作 $a_t^{\text{oracle}}$。
- **计算 3 项直接指标（按“全回合”与“提前终止回合的摔倒前最后 32 步”分层报告！）**：
  1. **开环 1..16 步归一化状态 MSE & 集成成员分歧度**（直接调用 `scripts/revision/evaluate_e1_dynamics.py` 的 `score_windows`）：对比 `medium-v0` vs `clean_delay_0` vs `fixed_delay_8`（全回合 / 摔倒前 32 步）vs `fixed_delay_16`（全回合 / 摔倒前 32 步）。*（为什么要单列“摔倒前 32 步”？因为如果把存活 1000 步的平稳期和摔倒前瞬态混在一起平均，OOD 误差尖峰会被严重稀释！）*
  2. **在线单步重建误差与策略动作放大率**：在 `fixed_delay_8/16` 的每步上，直接计算实际重建状态误差 $\|\bar{\hat{s}}_t^{\text{oracle}} - s_t^{\text{true}}\|_2$（归一化空间）以及动作误差 $\|\pi_\phi(\bar{\hat{s}}_t^{\text{oracle}}) - \pi_\phi(s_t^{\text{true}})\|_2$，区分“状态预测不准（R2）”与“微小状态误差被策略放大（R3）”。
  3. **状态分布偏移度（零额外开销）**：计算访问状态相对 `medium-v0` 标准化统计量的均值/95% 分位范数 $\|z_t\|_2$（以及最大单维 $|z_{t,j}|$），直接量化是否真的进入了分布外状态。
- **判定逻辑**：
  - 若 `fixed_delay_8/16`（尤其摔倒前 32 步）的开环 MSE 相对 `clean_delay_0` 暴涨（例如 > 3–5×）且 $\|z_t\|_2$ 显著偏大 $\implies$ 证实 **R2（时延诱导 OOD 状态误差）**；
  - 若 `fixed_delay_8/16` 的状态 MSE 与 `clean_delay_0` 接近，但动作误差大、且微小状态差导致提前终止 $\implies$ 证实 **R3（策略/混沌动力学敏感性主导）**；
  - 若 `clean_delay_0` 的 MSE 已明显高于 `medium-v0` $\implies$ 证实 **R1（训练重叠导致原 D-M4 低估了真实部署误差）**。
- **GPU 时长估算（Tesla T4）**：
  - 40 回合 `clean_delay_0`（0.42 ms/步）：< 20 秒；
  - 40 回合 `fixed_delay_8` + 40 回合 `fixed_delay_16`（oracle）：按 P2a 单配置 12 场景 ~9 分钟折算，2 场景 × 2 seed 约 **2–3 分钟**；
  - 离线调用 `score_windows` 与策略前向计算指标：< 30 秒。
  - **总计：约 3–5 分钟 T4 GPU 时间（< 0.1 GPU 小时）**，极其便宜且能彻底钉死 M4 的论文表述！

---

## Q6：方案中其他易受审稿人攻击的风险

1. **【工程硬漏洞，立即可修】`run_e2.py` 缺少与 P2a 归档逐位比对的会话预检**：
   - 核查 `scripts/revision/run_e2.py`（第 77–147 行）：目前仅核对了 `gpu_fingerprint()` 和 `package_versions` 字符串，**没有像 P2b-1（`prepare_p2b1.py`）和 E3（`README.md` 第 62 行）那样在开跑前重跑 20 回合 `in_order_age` × `fixed_delay_8` 做逐位等价预检**。
   - 鉴于 T0a/T0b 已证明 Hopper 对微小数值环境差异极度敏感，且 E2 要将新跑的 5,280 回合直接与归档的 480 回合 `in_order_age` 配对，必须在 `run_e2.py` 开跑前补上这 **15 秒**的逐位预检（seed 101 × `fixed_delay_8` × `in_order_age`）。
2. **【因果归因漏洞】E3 缺少 `full_hazard(τ*)` / `ack_map_hazard(τ*)` 导致无法分离 M1/M2/M3**：
   - 见 Q4.1 第 2 点。现 E2 在 seed 101/102 上跑了 `full_hazard(τ=12)` 和 `ack_map_hazard(τ=12)`，但 E3 只在留出 seed 103–105 上跑 `upper_quantile(τ*, α*)` 与 `ack_map_hazard(τ=48)`。若 E2 选了 $\tau^*=12$，留出集上就缺少“同一 $\tau^*$ 下的 `full_hazard` 与 `ack_map_hazard`”参照。补跑 1–2 个对照仅需 +27–54 分钟，就能在留出集上完成无懈可击的 M3 $\to$ M1 $\to$ M2 逐步消融瀑布。
3. **【先验强度与 $\tau$ 耦合风险】`prior_strength=2.0` 未随 $\tau$ 缩放**：
   - 见 Q1.2。当 $\tau$ 从 48 缩到 12（或 8）时，有效窗口样本量从 45.2 骤降至 12.5（或 8.5），固定 `prior_strength=2.0` 使先验权重占比被动放大 3.3–4.5 倍，在 `fixed_delay_16` 上尤为明显。如果审稿人读到源码，可能质疑“为何缩减时间常数却保留原绝对先验伪计数”。建议至少：(a) 改用 $\tau \in \{12, 24, 48\}$ 避开 $\tau=8$ 极端退化；(b) 在 CPU 端用 10 秒补验 `fixed_delay_8/16` 上 `prior_strength=2.0` 对 $\tau=12$ 的影响并写入说明（不建议在 E2 增加第三维网格，以免选参过拟合）。
4. **【审稿宏观风险】Hopper 单任务选参后的泛化与 $\ell=1$ 设定边界**：
   - E1–E3 只是 Hopper 上的关口验证；一旦 E3 完成，论文要投 *Applied Intelligence*，必须按既定规划用锁定的 $(\tau^*, \alpha^*)$ **零调参**跑到 **Walker2d + HalfCheetah + StackCube + 实测 5G/WiFi trace**（尤其是 HalfCheetah 作为非终止对照，检验不对称代价是否由摔倒终止驱动）。
   - 此外，原拒稿核心质疑（“无时间戳却有 $\ell=1$ 精确无损 ACK”）在重写引言和局限性时仍必须正面交代：明确对应的工程接口（keep-last 中间件缓冲 + 底层传输确认），并在 P3 视算力考虑补一个轻量 $\ell > 1$ 或小比例 ACK 丢包的退化敏感性附表，防止审稿人旧事重提。

---

## 建议的最终方案（供 Claude 逐条回复定稿）

综合 Q1–Q6，建议在 Codex 启动 E2-a / E2-b 前对现方案做以下 **6 项定向修订**（均在开跑前预注册，总新增 T4 GPU 时长仅约 **~0.5–1.0 小时**，换来显著更高的统计稳健性与审稿抗压能力）：

1. **修订 E2 网格（需更新 `prepare_e2.py` 与 E2 plan SHA）**：
   - 从 $\tau \in \{8, 12, 48\} \times \alpha \in \{0.75, 0.90, 0.95\}$ 改为 **$\tau \in \{12, 24, 48\} \times \alpha \in \{0.60, 0.75, 0.90\}$**（仍是 9 组，0 新增时长）；
   - 机制对照仍保持 `ack_map_hazard(τ=12)` 与 `full_hazard(τ=12)`（若定稿前先跑 5 秒 CPU 确认 `fixed_delay_16` 在 $\tau=12$ 无先验异常更佳）。
2. **修订 E2-a 可行性过滤与退路（更新 `aggregate_e2.py`）**：
   - 将“12 场景任一 2-seed 95% CI 上界 $< 0$”改为确定性实用非劣门控：**12 场景中任一场景 2-seed 配对均值 $< -100$（约 Hopper 无时延回报的 3%）即不可行**；
   - 主排序指标**维持不变**（4 个重点场景原始回报配对差等权均值，精确算术，同分先大 $\alpha$ 再大 $\tau$）；
   - 若 9 组全部不可行，退路改为**按 12 场景最差配对均值 $\min_s \bar{\Delta}_s$ 最大化选择**并明确标注 `feasible_count=0`，同时在 `selection.json` 中记录过滤前/后完整排名及每个被排除组合的违约场景。
3. **补齐 E2 会话逐位预检（更新 `run_e2.py`）**：
   - 在正式评测前执行 20 回合预检（seed 101 × `fixed_delay_8` × `in_order_age`），必须与 P2a 归档逐回合逐位一致，耗时约 15 秒。
4. **修订 E3 预注册假设与消融对照**：
   - **H1（主）**：`upper_quantile(τ*, α*) − in_order_age` 在 4 个重点场景中至少 2 个的 95% 区间下界 $> 0$（由 Rüger 1978 保证全局 FWER $\le 0.05$，不做会压垮 3-seed 功效的 Bonferroni），**且全部 12 个场景中没有 95% 区间上界 $< -100$ 的场景**（仍如实汇报全部 12 场景原始区间）；
   - **H2（次）**：维持 `upper_quantile(τ*, α*) − full_hazard(τ=48)` 在 $\ge 3/4$ 重点场景区间下界 $> 0$；
   - **H3（次，M1）**：维持 5-seed 合并 `ack_map_hazard(τ=48) − full_hazard(τ=48)` 在 `fixed_delay_8` 和 `ood_support_shift` 上区间下界 $> 0$；
   - **增补留出拆解对照**：若 $\tau^* \ne 48$，在 E3（seed 103–105）一并跑 `full_hazard(τ*)` 与 `ack_map_hazard(τ*)`（共 +54 min；若预算紧张至少补 `ack_map_hazard(τ*)` +27 min），使留出集上可完整拆解 M3 $\to$ M1 $\to$ M2 各自贡献；
   - 跨假设层采用固定顺序检验（H1 $\to$ H2 $\to$ H3）并附报 5-seed 描述性汇总表（明确标出 101/102 为选参种子）。
5. **增补廉价机制诊断 D-M4′（可与 E2 同会话顺带完成，仅 +3–5 min）**：
   - 在 Hopper seed 101/102 上对 `clean_delay_0`（direct）、`fixed_delay_8`（oracle）、`fixed_delay_16`（oracle）各 20 回合记录轨迹，分层比较“全回合 vs 摔倒前 32 步”的 1..16 步开环 MSE、集成成员分歧与动作偏差 $\|\pi_\phi(\hat{s}_t^{\text{oracle}})-\pi_\phi(s_t^{\text{true}})\|_2$，以直接证据坐实 M4 降级后的真实机制归因。
6. **维持先过 Hopper E3 再放行跨任务（E4/E5）的门控**：
   - E3 经 Claude 审核通过后，再锁定 $(\tau^*, \alpha^*)$ 零调参扩展至 Walker2d、HalfCheetah、StackCube 与实测网络 trace。

---

## 核实参考文献清单

1. Gneiting, T. (2011). Quantiles as optimal point forecasts. *International Journal of Forecasting*, 27(2), 197–207. [DOI:10.1016/j.ijforecast.2009.12.015](https://doi.org/10.1016/j.ijforecast.2009.12.015)
2. Rüger, B. (1978). Das maximale Signifikanzniveau des Tests: „Lehne $H_0$ ab, wenn $k$ unter $n$ gegebenen Tests zur Ablehnung führen“. *Metrika*, 25(1), 171–178.
3. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
