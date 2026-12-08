# 给 Gemini 的任务书：StackCube 补充实验设计（第 1 轮，2026-12-08）

**作者决定**：只重训 StackCube 的 5 个动力学模型，训练数据用重新生成的公开演示，按以下两部分运行 StackCube：
1. 按 E4 的标准跑 StackCube；
2. 在 StackCube 上加做 E6 式的代价比定 α 实验。

其余所有任务的数据、模型和已完成的结论一律不动。按惯例，方案先由 Gemini 与 Claude 讨论一致，再交给 Codex 执行。**定稿之前 Codex 不做 StackCube 的任何训练或评测。**

## 已知事实

- **扩散策略（DP）不读演示数据的数值，只读维度**（见 `gemini_e4_stackcube_analysis.md` Q1），所以继续使用原冻结的 DP 检查点。
- **CADR-DP 的动力学模型依赖 `state_mean`/`state_std`。** 等价检验（#69）判定重新生成的数据与原版不等价：5 个 seed 中有 4 个单步验证 MSE 相差 1.3–5.9%。所以必须用新数据重训动力学模型，让模型和数据重新配套。
- **新数据**：两次重新回放的文件逐字节一致（候选 A 的 SHA-256 为 `9f617dc3…`，详见 `results/revision/E4/stackcube_equivalence_report.md`）。
- **原训练配置保存在各检查点的 `payload["config"]` 中**（`train_cadr.py`），验证集划分由 `seed + 303` 决定。
- **到目前为止，没有运行过任何 StackCube 回合**，也没有人看过任何 StackCube 结果。
- **DP 评测路径目前只支持 `cadr_oracle_age`，不支持 `cadr_oracle_age_offset`**（`maniskill_diffusion.py` 第 267 行附近）。E6 校准需要新增这一功能，并沿用首包门控。

**锁定不变的部分**：τ=12，固定 α=0.90；StackCube 的旧基线使用 v1 自身的 τ=24；主端点为 `mean_success_occupancy`（百分点）；无害门槛 M = 3 pp；场景、方法和每 seed 回合数沿用 `E4E5_final_plan.md` 中的 StackCube 设定。

## 请设计并说明理由

**Q1 重训动力学模型。**
- 如何保证重训严格沿用原配置（超参、seed 101–105、划分规则、训练步数）？
- 训练后应该报告哪些质量指标？例如新验证 MSE 与原归档值的描述性对比、单步和多步误差。
- 是否需要设一个“训练质量门槛”（例如验证 MSE 不比原值差太多），不达标就不继续？门槛定多少？

**Q2 StackCube 主实验（沿用 E4 标准、单独判定）。**
- 原 E4-H1 是 Walker2d 与 StackCube 的联合检验，已经按“未完整执行”结案，不能再改写。
- 请为 StackCube 单独写一组预注册判定，包括主假设、次要假设、F1–F3，以及检验水平。只有一个任务，是否还需要 Holm 校正？

**Q3 StackCube 的 E6（代价比定 α）。**
- **校准阶段**（seed 101/102）：用哪两个固定时延场景？StackCube 的 `max_delay=8`，可用的固定时延有 1、2、4、8。偏移取 ±1，端点用 occupancy。DP 一次规划会执行 8 步动作（动作块），年龄偏移应作用在每次重新规划的那一刻，还是作用在每一步？
- **方向性预测**：机械臂叠方块不会“摔倒”，但一旦失误就前功尽弃。你预测 α̂_StackCube 会落在 HalfCheetah（0.40）与 Hopper（0.75）之间的哪个位置？预测必须在校准运行之前写定。
- **留出阶段**（seed 103–105，评测种子加 10,000,000）：
  - 方法：in_order、full_hazard(24)、full_hazard(12)、uq(0.90)、uq(α̂)、direct（仅无时延）。
  - 每 seed 每场景跑多少回合才有足够的检验力？原设定是 10 回合；作者表示算力充足。
  - 预注册假设怎么写？
- **DP 新增偏移功能**：需要哪些测试来保证默认路径逐位不变？

**Q4 论文写法。** 作者的意见是：正文按事实写“StackCube 的动力学模型用 ManiSkill 官方公开演示数据训练”，附录复现说明里写一句“使用重新回放的演示”，不讲数据丢失的经过。请确认这种写法在学术上是否足够诚实，以及 StackCube 的结果如何与 E4 的 MuJoCo 部分、E6 的三个任务合在一起呈现。

**Q5 风险与成本。** 列出主要风险，并估算 T4 时间：重训、StackCube 主实验、E6 校准、E6 留出。

## 交付方式

- 新分支 `gemini/stackcube-v2-design`，只新增 `docs/revision/notes/gemini_stackcube_v2_design.md`，开 PR。不改代码，不跑 GPU。
- 所有数字要能在仓库文件中找到出处。
- 结尾写“建议方案”，列出可以直接交给 Codex 的执行步骤。

之后 Claude 逐条回复（`notes/stackcube_v2_discussion.md`），一致后写定稿 `notes/StackCube_v2_final_plan.md`。
