# E2 Hopper 选参执行方案

执行范围以 [作者确认的 E2 方案](../README.md) 为准。E1 结果与 E2 代码和配置均经 Claude 审核后，方可在 Colab Tesla T4 上启动 E2。正式 E2 评测尚未开始。

## 配对评测范围

仅使用冻结的 Hopper seed 101 和 102。所有方法沿用 P2a 的 12 个场景、每场景 20 回合和原有评测种子。留出种子 103–105 留给 E3。

| 方法 | 配置与用途 | 回合数 |
| --- | --- | ---: |
| `upper_quantile` | τ（`posterior_decay_time`）取 8、12、48，α（`age_quantile`）取 0.75、0.90、0.95。九组参与选参 | 4,320 新评测 |
| `ack_map_hazard`、`full_hazard` | τ 均为 12。两种机制对照提供描述性结果 | 960 新评测 |
| `in_order_age` | 复用 P2a 的两组逐回合归档作为配对参照 | 480 归档 |

共执行 22 个新配置、5,280 个新回合，另配对 480 个归档回合。开跑前核对经审查的配置、冻结输入、P2a 参照及对应的 GPU 和软件版本。

## 预注册排序

在 `drifting_to_long_delay`、`markov_switching`、`ood_support_shift` 和 `ood_changepoint` 四个重点场景内，按相同场景、训练种子及评测回合种子配对。每对先以候选方法的原始回报减去 `in_order_age` 的原始回报。每组参数的排序分数是这 160 个差值的等权平均，即四个场景、两个训练种子及每组 20 个回合等权。

排序对归档的二进制浮点回报使用精确算术。先取分数最高的一组；精确同分时先取较大的 α，再取较大的 τ。区间和逐种子差值用于描述结果。选定的 `(τ*, α*)` 写入 E2 结果 PR，审核通过后锁定用于 E3。

## Colab 命令与产物

```bash
cd "$CADR_ROOT"
python scripts/revision/run_e2.py \
  --manifest results/revision/E2/plan/manifest.json \
  --project-root "$CADR_ROOT" --reference "$P2A_REFERENCE" \
  --outputs "$E2_OUTPUTS" --python "$HOPPER_PYTHON"
```

`P2A_REFERENCE` 指向经校验、含 seed 101/102 `in_order_age` 评测证据的归档目录。`--outputs` 指定的目录保存 `e2_status.json`，跟踪评测、汇总及最终状态。`execution_receipt.json` 验证逐回合评测完成，随各配置结果和日志私下归档。确认 `e2_status.json` 为 `complete` 后，从 `outputs/summary/` 提交汇总和选参记录供审查。
