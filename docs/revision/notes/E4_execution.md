# E4 跨任务验证执行说明

本阶段使用 E2 锁定的 τ=12、α=0.90，设计见 [E4/E5 定稿](E4E5_final_plan.md)。E4、E5 的实现均经审核合并后启动正式回合。三个任务均复用冻结策略及动力学模型。StackCube 保持动作分块长度为 8。

| 任务 | 正式回合 | Colab 环境 |
| --- | ---: | --- |
| Walker2d | 4,000 | Tesla T4，IQL |
| HalfCheetah | 2,500 | Tesla T4，IQL |
| StackCube | 1,100 | Tesla T4，ManiSkill DP |

每个会话先执行 P2a 硬件预检。IQL 比较 Hopper seed 103 的 20 回合。ManiSkill 比较 PickCube seed 101 的前 2 回合。随后对每个新任务按相同配置重复执行前 2 回合，逐位比较评测种子、回合长度和原始回报，StackCube 另比较逐步成功标志。无时延 direct 和 upper quantile 配置先行，F3 通过后进入其余配置。任一核对失败均停止并写入运行回执。

StackCube 无时延采用 direct 和 upper quantile 的逐位门控。与 in_order_age 的 F1 无害区间在四个实测时延场景上计算。无时延的 in_order_age 对照在结果中标为未测。DP 逐步成功数据只在 StackCube 任务预检和无时延门控记录。

两个会话使用同一主线合并提交和冻结工作清单。P2a 归档根包含 `inventory/` 及 `outputs/`。每个会话恢复自身任务及预检所用的冻结资产。

```bash
python -B scripts/revision/run_e4.py run --manifest results/revision/E4/plan/manifest.json --project-root "$PWD" --reference "$P2A_REFERENCE" --outputs "$E4_OUTPUTS" --session iql --python "$IQL_PYTHON"
python -B scripts/revision/run_e4.py run --manifest results/revision/E4/plan/manifest.json --project-root "$PWD" --reference "$P2A_REFERENCE" --outputs "$E4_OUTPUTS" --session maniskill_dp --python "$DP_PYTHON" --maniskill-root "$MANISKILL_ROOT"
```

合并两个会话的输出目录后，汇总命令会复核预检、逐回合摘要哈希和全部场景覆盖。

```bash
python -B scripts/revision/run_e4.py aggregate --manifest results/revision/E4/plan/manifest.json --project-root "$PWD" --reference "$P2A_REFERENCE" --outputs "$E4_OUTPUTS" --output "$E4_SUMMARY"
```

Walker2d、HalfCheetah 的 Minari HDF5 和 StackCube 的转换演示按恢复索引核对。全部输入须匹配历史 SHA-256。逐回合结果和恢复资产私下存储。
