# E6 执行说明

按 [E6 定稿](E6_final_plan.md) 在 Colab Tesla T4 执行。实现 PR 经 Claude 审核合并后，先做第一阶段。第二阶段等待第一阶段结果和三个 α̂ 锁定。两阶段使用冻结权重，各自通过 Hopper P2a 的 20 回合逐位预检，并在每个任务的首个单元格做两次 2 回合逐位复核。留出阶段还需通过各任务、各种子的无时延逐位门控。

## 第一阶段

训练 seed 101、102。三个任务各评测固定 2 步和固定 4 步延迟，使用首包到达后施加的 −1、0、+1 特权年龄偏移，共 720 个正式回合。保持评测配置的基础评测种子。

```bash
python -B scripts/revision/prepare_e6.py --phase calibration --output "$E6_CALIBRATION_PLAN"
python -B scripts/revision/run_e6.py --manifest "$E6_CALIBRATION_PLAN/manifest.json" --reference "$P2A_REFERENCE" --outputs "$E6_RUNS" --python "$IQL_PYTHON"
python -B scripts/revision/aggregate_e6.py --manifest "$E6_CALIBRATION_PLAN/manifest.json" --reference "$P2A_REFERENCE" --outputs "$E6_RUNS" --output "$E6_CALIBRATION_RESULT"
```

第一阶段结果 PR 提供 `calibration.json`、场景代价和截断情况、汇总报告与回执哈希。Claude 核对后，将三个 α̂、`calibration.json` 的 SHA-256、评测清单与执行回执的 SHA-256、提交与源文件指纹写入 `results/revision/E6/calibration/review_lock.json`。可在同一个结果 PR 中把审核锁的 SHA-256 写入 `prepare_e6.py`，以 Git 中的 LF 版本为准。未锁定前，留出计划没有可执行配置。

## 第二阶段

训练 seed 103、104、105。所有方法使用基础评测种子加 10,000,000。每场景每个训练种子 20 回合。五种延迟适配方法覆盖四个重点场景及无时延，direct 只跑无时延。每个 α̂ 等于 0.90 的任务省去一组重复配置，共减少 300 回合。计划最多包含 4,680 个正式回合。

```bash
python -B scripts/revision/prepare_e6.py --phase holdout --calibration-lock "$E6_CALIBRATION_LOCK" --output "$E6_HOLDOUT_PLAN"
python -B scripts/revision/run_e6.py --manifest "$E6_HOLDOUT_PLAN/manifest.json" --reference "$P2A_REFERENCE" --outputs "$E6_RUNS" --python "$IQL_PYTHON" --calibration-lock "$E6_CALIBRATION_LOCK"
python -B scripts/revision/aggregate_e6.py --manifest "$E6_HOLDOUT_PLAN/manifest.json" --reference "$P2A_REFERENCE" --outputs "$E6_RUNS" --output "$E6_HOLDOUT_RESULT" --calibration-lock "$E6_CALIBRATION_LOCK"
```

留出汇总包括逐场景绝对结果、配对结果、四场景等权汇总与 E6-H1、E6-H2、E6-H2b 判定。第一阶段的 E6-H0 为点估计比较。E6 是在观察 E4 结果后预注册的后续研究。逐回合结果、冻结模型及数据按既定流程私下存储。
