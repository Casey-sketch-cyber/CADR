# E5 Hopper 实测网络轨迹回放

采用 [E4/E5 定稿](E4E5_final_plan.md) 中的独立外推检验。Hopper 复用五个冻结 IQL 策略和动力学模型，训练种子为 101–105。四种方法分别是 `direct`、`full_hazard(τ=48)`、`in_order_age`、`upper_quantile(τ=12, α=0.90)`。五条轨迹各按原始和四倍时延尺度回放，每个种子、方法和场景使用同一套 20 个评测种子，共 4,000 个正式回合。

## CPU 轨迹审计

在 Colab 恢复清单锁定的五条 CSV 后，按以下命令生成 10 行汇总。公开文件保留轨迹标识、文件哈希和汇总值。

```bash
python -B scripts/revision/audit_e5_traces.py \
  --project-root "$CADR_ROOT" \
  --output "$CADR_ROOT/results/revision/E5/trace_distribution.csv"
```

默认从 `data/processed/` 读取轨迹，也可以通过 `--trace-root` 指定包含 `wifi/` 和 `5g/` 的上级目录。按 `duration_steps` 展开每个 CSV 行覆盖的控制步，报告实际被回放的整数时延最近秩分位数、最大值及比例。转换以半 RTT 作为单程时延估计，`x4` 先放大该估计，再按 50 ms 控制间隔量化，等效于使用 80 Hz 延迟尺度。仿真沿用冻结配置的控制步和动力学。达到 32 步的比例分解为测得时延超限后截断、测得时延恰好量化为 32、5G 采样间隙推断的中断及 WiFi 探测失败。回放将中断对应的包延迟设为 32 步。

乱序率使用实际延迟通道计算。若一个包交付时已有生成时间更晚的包交付，则将它计为乱序。同一步到达按包序号处理。审计按回放器的规则顺序读入各段并循环，先预热至少 32 步，再统计完整周期内生成的包并等待这些包全部交付。

## 两层预检和正式运行

等待 E4、E5 实现通过审核并合并后，在归档同型号、同驱动和同依赖的 Colab Tesla T4 上运行。进程首先重现 Hopper 训练种子 103、固定 8 步时延、`in_order_age` 的 20 回合 P2a 结果。种子、长度和 float64 回报须逐位一致。随后对种子 101、`wifi_gateway_native`、`in_order_age` 独立运行两次前 2 回合，核对种子、长度和回报。任一预检失败即停止正式评测。进程会重新生成审计，与审核合并的 CSV 比对，并记录冻结输入、轨迹和输出哈希。

```bash
cd "$CADR_ROOT"
"$HOPPER_PYTHON" -B scripts/revision/run_e5.py \
  --project-root "$CADR_ROOT" --manifest results/revision/E5/plan/manifest.json \
  --reference "$P2A_REFERENCE" --outputs "$E5_OUTPUTS" --python "$HOPPER_PYTHON"
```

P2a 归档需要 `inventory/manifest.json`、种子 103 的 `in_order_age` 配置、批次回执及该方法的汇总。运行状态见 `e5_status.json`，最终汇总在 `summary/`。逐回合摘要和运行回执私下归档。

## 统计与判定

先配对计算回报差。每档汇总时对同一训练种子和回合位置上的五条轨迹取等权均值，再进行 10,000 次先抽训练种子、后抽回合的配对层次 bootstrap，随机种子为 20261124。E5 通过须同时满足两档相对 `direct` 的 95% 区间下界均大于零，全部 10 个组合相对 `in_order_age` 的 95% 区间上界均不低于 −100，以及四倍时延档相对 `full_hazard(48)` 的 95% 区间下界大于零。三个判定分别记录，并报告每条轨迹和各方法之间的配对差值及区间。
