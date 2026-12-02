# E2 Hopper 选参执行方案

执行范围以 [E2/E3 定稿](E2E3_final_plan.md) 为准。E1 结果已审核。E2-a 的代码与配置经 Claude 审核后，在 Colab Tesla T4 上启动正式评测。

## 配对评测范围

仅使用冻结的 Hopper seed 101 和 102。所有方法沿用 P2a 的 12 个场景、每场景 20 回合和原有评测种子。留出种子 103–105 留给 E3。

| 方法 | 配置与用途 | 回合数 |
| --- | --- | ---: |
| `upper_quantile` | τ（`posterior_decay_time`）取 8、12、48，α（`age_quantile`）取 0.60、0.75、0.90。九组参与选参 | 4,320 新评测 |
| `ack_map_hazard`、`full_hazard` | τ 均为 12。两种机制对照提供描述性结果 | 960 新评测 |
| `in_order_age` | 复用 P2a 的两组逐回合归档作为配对参照 | 480 归档 |
| 会话预检 | seed 101、`fixed_delay_8`、`in_order_age`，使用同一 Colab 会话 | 20 预检 |

正式网格包含 22 个配置和 5,280 个新回合，配对参照包含 480 个归档回合。运行前核验配置、冻结输入、P2a 参照、GPU 和软件版本，再执行 20 个预检回合。预检逐回合核对评测种子、回合长度和原始回报的位模式。任何一项不一致即中止，正式网格只有在预检通过后才启动。预检回合单独记录。

## 预注册筛选与排序

每个场景按训练种子及评测回合种子配对，计算候选方法相对 `in_order_age` 的原始回报差。两个训练种子等权。对每个候选组，只要 12 个场景中有一个场景的配对均值严格小于 −300，该组即被排除。

在可行组中，按 `drifting_to_long_delay`、`markov_switching`、`ood_support_shift` 和 `ood_changepoint` 四个场景配对均值的等权平均排序。精确同分时依次优先选择较大的 α 和较大的 τ。九组均被排除时，按各组在 12 个场景中的最差配对均值从高到低排序，精确同分时依次比较四场景均值、较大的 α、较大的 τ。

筛选、排序和同分判定均对原始浮点回报使用精确算术。`selection.json` 保存过滤前后排名、各组违规场景及其配对均值、可行组数和是否启用退路。区间和逐种子差值用于描述结果。选定的 `(τ*, α*)` 写入 E2 结果 PR，审核通过后锁定用于 E3。

## Colab 命令与产物

```bash
cd "$CADR_ROOT"
python scripts/revision/run_e2.py \
  --manifest results/revision/E2/plan/manifest.json \
  --project-root "$CADR_ROOT" --reference "$P2A_REFERENCE" \
  --outputs "$E2_OUTPUTS" --python "$HOPPER_PYTHON"
```

`P2A_REFERENCE` 指向经校验、含 seed 101/102 `in_order_age` 评测证据的归档目录。`--outputs` 指定的目录保存 `e2_status.json`，跟踪预检、评测、汇总及最终状态。`execution_receipt.json` 记录预检与正式评测的核验信息，随各配置结果和日志私下归档。确认 `e2_status.json` 为 `complete` 后，从 `outputs/summary/` 提交汇总和选参记录供审查。
