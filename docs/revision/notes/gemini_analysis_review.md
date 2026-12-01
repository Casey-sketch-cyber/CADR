# Claude 对 Gemini 方向分析（#31）的审核（2026-12-01）

## 1. 核实结果

**数据**：报告引用的关键数字与 `results/revision/T6/` 的表逐一核对，全部一致。
- Hopper seed 101/102：`ack_map_hazard − full_hazard` 在 fixed_delay_8 为 +899.1 [282.7, 1630.8]，在 ood_support_shift 为 +586.9 [342.2, 860.2]；`fixed_prior − full_hazard` 在 markov 为 +464.6 [155.9, 787.7]；`state_mean − action_mean` 在 fixed_delay_8 为 +805.3。
- ood_support_shift 上 `ack_map_hazard − in_order_age` 逐 seed 为 +832 / +82。
- `clean_direct − oracle` 在 fixed_delay_8、ood_support_shift、fixed_delay_16 分别为 845.9、1167.1、2084.2。
- PickCube `ood_changepoint` 的变点后成功占用率：full_hazard 27.20%，in_order 36.03%，oracle 36.33%。

**P2b-1 开局截断混杂**：Gemini 指出的问题成立。长时延场景中，第一个包到达之前真实年龄等于 t，+2 被截回精确值，−2 却从开局就出错并很快摔倒。因此 ±2 在 fixed_delay_8 和 ood_support_shift 的“通过”并不可靠，不对称的有效证据主要来自 ±1 在 fixed_delay_4、markov（以及描述性的 iid）上的结果。论文中要如实说明。

**文献**：Hocken–Salehi–Marshall 1983（Int. J. Control 38(2), 433–447）、Gneiting 2011（JASA）、Xiao & Zhang 2017（OCAM 38(5), 880–892）、DFBT（arXiv 2505.00546，ICML 2025）、Wafi 2026（arXiv 2611.00668）均核实存在。

**更正**：
- 报告称第一版文献树中的 “Yang–Fu–Zhang” 是混淆，这一判断**不对**。该文真实存在：Yang, Fu, Zhang, *Optimal state estimation using randomly delayed measurements without time stamping*, Int. J. Robust Nonlinear Control, 2013（DOI 10.1002/rnc.3016）。第一版里写的年份 2014 有误，应为 2013。它和 Xiao & Zhang 2017 都应引用。
- “分位数是非对称分段线性损失下的最优点估计”，更直接的出处是 Gneiting 2011, *Quantiles as optimal point forecasts*, Int. J. Forecasting 27(2), 197–207，建议与 JASA 那篇一起引用。
- 写作中避免“首次”这类绝对表述，除非文献检索能支持。

## 2. D-M3a：估计器遗忘速度诊断（Claude 已在 CPU 上完成）

脚本 `scripts/revision/estimator_lag_sweep.py`，每个场景 8 回合，只统计观测变化步。ood_changepoint 只统计突变后的窗口 t∈[250, 310)。

| 场景 | τ=48（现用）：MAP 命中 / MAP 偏差 | τ=12 | τ=8 |
|---|---|---|---|
| ood_changepoint（突变后） | 0.36–0.37 / −3.3 | 0.67–0.69 / −0.2 至 +0.05 | 0.72 / +0.2 至 +0.3 |
| markov_switching | 0.76 / −0.59 | 0.77 / −0.19 至 −0.24 | 0.77 / −0.07 至 −0.15 |
| iid_in_support | 0.88 / −0.13 | 0.87 / −0.11 | 0.86 / −0.09 |
| ood_support_shift | 0.78 / +0.85 | 0.78 / +0.85 | 0.77–0.78 / +0.8 |

（范围对应 prior_strength ∈ {0.2, 2.0}，先验强度的影响很小。）

结论：
- **M3（窗口惯性）成立**：τ=48 在突变后造成严重低估，命中率从 0.72 降到 0.37；markov 中造成持续的低估偏差。
- **快遗忘在平稳场景几乎没有代价**：iid 和 ood_support_shift 的命中率不变。Gemini 预想的“快遗忘增大方差”在推断层面没有出现。
- 上分位数 α=0.9 在所有场景都偏向高估（+0.17 至 +1.07），α=0.75 更接近平衡。
- 这是只看推断的结果，控制层面的效果要用 GPU 实验确认。

## 3. 采纳的方向与修订后的计划

**采纳 Gemini 推荐的 D+ 方向**：论文主线改为“冻结策略在隐藏观测年龄下，推断准确 ≠ 控制更好”的机制分析，加上一个统一的单年龄决策规则（快遗忘估计 + 上分位数；α=1 时就是“按顺序到达”）。首投 Applied Intelligence。

**对 Gemini 计划的修改**：
1. **遗忘时间 τ 作为方法的一部分，和 α 一起在 seed 101/102 上选**，选定后锁死再到留出 seed 上检验。不允许在看到留出结果后再调。
2. **E3 不采用“分档通过”这类事后可调的说法**，而是在开跑前预注册一个主假设和两个次假设，结论按实际通过的假设来写（见 README）。
3. D-M2 的补充偏移实验要**去掉开局截断混杂**：只在第一个包到达之后施加偏移。
4. D-M5（动作抖动）暂缓，列为“有更好”。
5. E4、E5（跨任务）等 Hopper 的 E3 结果审核后再定。
