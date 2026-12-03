# E3 Hopper 留出检验执行说明

执行依据为 [E2/E3 定稿](E2E3_final_plan.md) 和 [E2 审核锁参](E2_review.md)。使用经过审核的 E2 锁参 τ=12、α=0.90。正式评测须在本实现审核并合并后启动。

## 工作量与预检

在一台 Colab Tesla T4 上评估提前冻结的 Hopper seed 103、104、105，每个方法运行 12 个场景，每场景 20 回合。新方法为固定的 `upper_quantile(12, 0.90)`、`ack_map_hazard(48)`、`full_hazard(12)` 和 `ack_map_hazard(12)`，共 12 组、2,880 个回合。复用 P2a 在相同训练种子和回合种子上的 `in_order_age`、`full_hazard(48)`、`full_legacy`、`cadr_oracle_age` 和 `direct`。

同一会话先重跑 seed 103、`fixed_delay_8` 的 `in_order_age` 20 回合。回合种子、长度和原始回报的 float64 字节须与 P2a 完全一致。预检单独计数，任一字段不一致即中止。正式工作量按相同种子和场景配对，GPU、软件、输入哈希以及源码绑定到运行回执。

## 假设与结果范围

- H1 是唯一确证性假设。与 `in_order_age` 比较，四个重点场景至少两个的 95% 配对层次 bootstrap 区间下界严格高于零，同时 12 个场景中所有区间上界均不低于 −100。
- H2 是单独报告的次要假设。与 `full_hazard(48)` 比较，四个重点场景至少三个的区间下界严格高于零。
- H3 是单独报告的次要假设。`ack_map_hazard(48)` 减 `full_hazard(48)`，合并五个种子，固定 8 步时延与 `ood_support_shift` 两个场景的区间下界均须严格高于零。种子 101/102 的两种方法使用 P2a 对应的归档结果。
- 另报告所有 12 个场景和四阶方法拆解，及标明 101/102 曾用于选参的五种子描述性结果。H1 和 H2 只使用 103–105。涉及 seed 101/102 的 τ=12 方法使用已归档的 E2 数据。

## Colab 命令

```bash
cd "$CADR_ROOT"
"$HOPPER_PYTHON" -B scripts/revision/run_e3.py \
  --manifest results/revision/E3/plan/manifest.json \
  --project-root "$CADR_ROOT" --reference "$P2A_REFERENCE" \
  --e2-reference "$E2_REFERENCE" --outputs "$E3_OUTPUTS" --python "$HOPPER_PYTHON"
```

`P2A_REFERENCE` 指向包含 `inventory/` 和 `outputs/` 的 P2a 归档根目录。`E2_REFERENCE` 指向含 `CADR/results/revision/E2/plan/` 和 `E2-run/` 的已核验 E2 私有归档根目录。用 `e3_status.json` 查看预检、正式评测和汇总状态。最终汇总位于 `summary/`。逐回合结果、日志和完整回执私下归档。
