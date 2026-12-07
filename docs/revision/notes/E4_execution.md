# E4 跨任务验证执行说明

本阶段使用 E2 锁定的 τ=12、α=0.90，设计见 [E4/E5 定稿](E4E5_final_plan.md)。E4、E5 的实现均经审核合并后启动正式回合。三个任务均复用冻结策略及动力学模型。StackCube 保持动作分块长度为 8。

| 任务 | 正式回合 | Colab 环境 |
| --- | ---: | --- |
| Walker2d | 4,000 | Tesla T4，IQL |
| HalfCheetah | 2,500 | Tesla T4，IQL |
| StackCube | 1,100 | Tesla T4，ManiSkill DP |

每个会话先执行 P2a 硬件预检。IQL 比较 Hopper seed 103 的 20 回合。ManiSkill 比较 PickCube seed 101 的前 2 回合。随后对每个新任务按相同配置重复执行前 2 回合，逐位比较评测种子、回合长度和原始回报，StackCube 另比较逐步成功标志。无时延 direct 和 upper quantile 配置先行，F3 通过后进入其余配置。任一核对失败均停止并写入运行回执。

StackCube 无时延采用 direct 和 upper quantile 的逐位门控。与 in_order_age 的 F1 无害区间在四个实测时延场景上计算。无时延的 in_order_age 对照在结果中标为未测。DP 逐步成功数据只在 StackCube 任务预检和无时延门控记录。

两个会话使用同一冻结工作清单。P2a 归档根包含 `inventory/` 及 `outputs/`。每个会话恢复自身任务及预检所用的冻结资产。已发表的 MuJoCo 汇总清单固定了先前主线提交的回执哈希，后续汇总据此复核该会话。

```bash
python -B scripts/revision/run_e4.py run --manifest results/revision/E4/plan/manifest.json --project-root "$PWD" --reference "$P2A_REFERENCE" --outputs "$E4_OUTPUTS" --session iql --python "$IQL_PYTHON"
python -B scripts/revision/run_e4.py run --manifest results/revision/E4/plan/manifest.json --project-root "$PWD" --reference "$P2A_REFERENCE" --outputs "$E4_OUTPUTS" --session maniskill_dp --python "$DP_PYTHON" --maniskill-root "$MANISKILL_ROOT"
```

合并两个会话的输出目录后，汇总命令会复核预检、逐回合摘要哈希和全部场景覆盖。

```bash
python -B scripts/revision/run_e4.py aggregate --manifest results/revision/E4/plan/manifest.json --project-root "$PWD" --reference "$P2A_REFERENCE" --outputs "$E4_OUTPUTS" --output "$E4_SUMMARY"
```

## StackCube 遗失演示的内容验证

等价检验的实现 PR 合并后，在 Colab Tesla T4 上执行 [E6 定稿](E6_final_plan.md) 第 1 节。归档目录须包含五个 `formal_v1_dp_dynamics_stackcube_seed*/summary.json`，冻结权重位于项目的 `runs/` 下。

```bash
python -B scripts/revision/verify_stackcube_equivalence.py --project-root "$PWD" --candidate-a "$REPLAY_A" --candidate-b "$REPLAY_B" --archives-root "$V1_ARCHIVES" --output "$VERIFICATION_REPORT"
```

验证报告单独提交给 Claude 审核。采用经过审查合并的 `results/revision/E4/stackcube_equivalence.json` 作为后续执行凭据。通过后将文件 A 放在冻结清单指定的 StackCube HDF5 路径。执行器读取文件 A 的锁定哈希，其他输入和所有正式配置继续按原始清单验证。等价失败或无法验证时，使用已完成的 MuJoCo 归档执行上述汇总命令，生成 `C_incomplete_no_stackcube`，记录 E4-H1 未获确证。逐回合结果和恢复资产按既定流程私下存储。

等价判定完成后，可从已冻结的 seed 101 v1 配置另存一个诊断配置，只保留 `fixed_delay_4` 的 `cadr_dp`（full legacy）评测和原来的 20 回合种子。与历史 v1 做描述性对照，注明硬件不同。该对照与原运行清单的结构核对均为辅助证据。
