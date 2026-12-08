# StackCube v2 主实验执行说明

按 [定稿第 2 步](StackCube_v2_final_plan.md#2-第-2-步stackcube-主实验codexstackcube-v2-main)执行。`prepare_stackcube_v2_main.py` 固定了 Claude 在 #82 审核的重训锁 SHA-256，并通过 `load_reviewed_checkpoints` 逐一核对 5 个新动力学检查点。数据为候选 A，策略使用 5 个原冻结 DP 检查点。本实现经审核合并后执行。

```bash
python -B scripts/revision/prepare_stackcube_v2_main.py --output "$SC_MAIN_PLAN"
python -B scripts/revision/run_stackcube_v2_main.py --manifest "$SC_MAIN_PLAN/manifest.json" --reference "$P2A_REFERENCE" --outputs "$SC_MAIN_PRIVATE" --python "$DP_PYTHON" --maniskill-root "$MANISKILL_ROOT"
python -B scripts/revision/aggregate_stackcube_v2_main.py --manifest "$SC_MAIN_PLAN/manifest.json" --reference "$P2A_REFERENCE" --outputs "$SC_MAIN_PRIVATE" --output "$SC_MAIN_PUBLIC"
```

先在 Colab Tesla T4 上复核归档 PickCube P2a 的 2 个回合，再重复 StackCube 首个时延单元格（seed 101，`in_order_age`，`fixed_delay_4`，两次各 2 回合）。通过预检后先跑 5 对无时延对照，逐位核对种子、回合长度、回报和成功指标，并逐步核对成功数组。发现第一处 SC-F3 失败即停止，汇总记录 `implementation_abort` 和对应的证据。

完整评测包含 35 份配置、1,100 个正式回合。`clean_delay_0` 只有 `direct` 和 `upper_quantile`，因此 SC-F1 的 `in_order_age` 对比覆盖 4 个时延场景，clean 对比记录为未测量。SC-F3 单独报告 5 对 clean 比较。请 Claude 在实现 PR 中核对这一覆盖口径。

完整结果单独提交至 `results/revision/StackCube_v2/main/`。发布 `absolute.csv`、`paired.csv`、`pooled.csv`、`timing.csv`、`decision.json`、`report.md` 和 `manifest.json`。执行回执、回合记录、检查点及输入数据留在私有归档。已结案的 E4 使用原有的判定路径和结果文件。
