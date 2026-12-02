# D-M4′ Hopper 分布外状态诊断

执行范围来自 [E2/E3 定稿](E2E3_final_plan.md)。仅使用冻结的 Hopper seed 101 和 102。每个种子重放 P2a 的 `clean_delay_0`（direct）、`fixed_delay_8`（oracle 年龄）和 `fixed_delay_16`（oracle 年龄），每组 20 回合，共 120 个回合。

## 记录与指标

每个决策记录动作执行前的真实状态、实际执行的动作、执行后的真实状态、终止标志，以及按该步真实观测年龄重建的集成平均状态。记录覆盖回合最后一个动作及其对应的终止状态。对无延迟直接策略，重建输入取当步真实观测。动作偏差并列报告两项欧氏距离，即集成平均重建状态与真实状态的策略动作差异，以及实际执行动作与真实状态策略动作的差异。两项均在回合结束后计算。无延迟直接策略的两项偏差须为零。

模型预测误差沿用 E1 的 16 步完整且互不重叠的窗口以及冻结状态归一化，在同一起点按记录动作推出 1–16 步的归一化 MSE，分别报告集成均值状态和成员平均的误差。比较使用 E1 已归档的 `medium-v0` 曲线。另报告逐步重建状态的归一化欧氏误差，以及真实状态标准化后 ‖z‖ 的均值、95% 分位和单维最大 |z|。

全回合汇总覆盖所有采集回合。提前终止定义为环境报告 `terminated` 且步数短于既定回合上限。单列这些回合的数量及终止前最多 32 个决策的指标。全回合窗口从回合起点对齐，尾部窗口从终止状态向前对齐。尾部不足 16 步的回合计入逐步指标，并保留实际可用于开环误差的窗口数。正负差异随实际结果完整报告。

## Colab 执行

D-M4′ 在实现审核后使用 E2 的 Colab Tesla T4 会话。启动时核对该会话已通过 E2 的逐位预检，并校验六组 D-M4′ 的 P2a 归档证据。汇总前逐回合比较评测种子、回合长度和原始回报的 float64 字节。任一组不一致即中止汇总。

```bash
cd "$CADR_ROOT"
"$HOPPER_PYTHON" -B scripts/revision/run_dm4prime.py \
  --manifest results/revision/E2/dm4prime/plan/manifest.json \
  --project-root "$CADR_ROOT" --outputs "$DM4_OUTPUTS" \
  --e2-receipt "$E2_OUTPUTS/execution_receipt.json" --reference "$P2A_REFERENCE" \
  --python "$HOPPER_PYTHON"
```

`P2A_REFERENCE` 指向经校验的归档，其中包含两种子下的 `direct`、`cadr_oracle_age` 与 E2 的 `in_order_age` 证据。`dm4prime_status.json` 跟踪采集和汇总。`summary/` 中的 `step_metrics.csv`、`open_loop_mse.csv`、`manifest.json` 和 `report.md` 可提交审核。轨迹、逐回合结果和执行日志私下归档。
