# E1 Hopper 机制诊断执行方案

依据 [Claude 审核及作者确认](../README.md)，两项诊断均使用冻结的 Hopper seed 101 和 102 资产。正式运行以 Tesla T4 为准，评测开始前核对已提交的 [E1 清单](../../../results/revision/E1/plan/manifest.json)、归档 P2a 的输入摘要和 Hopper 软件版本。

## D-M2′ 首包到达后施加年龄偏移

在 `fixed_delay_2` 和 `drifting_to_long_delay` 上运行四个偏移量（−2、−1、+1、+2），每个种子、场景及偏移配置为 20 回合，共 320 个回合。使用 P2a 的场景定义、种子序列和冻结权重。从通道首次交付真实数据包的决策起启用偏移，回合重置时清除启用状态。初始观测由通道重置提供，首次到达由评估器从真实交付事件读出，并限于该特权诊断。

逐场景报告原始 Hopper 回报，以及 −1 对 +1、−2 对 +2 的差值和 95% 配对层次 bootstrap 区间。先按相同训练种子、场景及回合种子作差，再等权汇总两个种子。使用与 P2a 相同的固定重采样种子和 10,000 次重采样。实际偏移均值及完全截断比例以启用后的决策数为分母，同时分别报告启用前后的计数。回合内无实际包到达时，该回合对启用后分母的贡献为零。

## D-M4 开环预测误差

对干净 Hopper medium-v0 基准轨迹，在每回合内从第 0、16、32 等步选取完整且互不重叠的 16 步窗口。所有种子和步长共用这些窗口。每个模型成员从同一真实初始观测出发，以记录动作递推各自的预测状态，按部署规则逐步截断。使用该种子冻结 IQL 检查点中的状态归一化参数计算误差。轨迹可能与动力学拟合数据重叠，因此报告定位为基准机制诊断。

主曲线为先取集成预测状态均值、再对状态分量和窗口计算的归一化 MSE。另列各成员 MSE 的均值，分别报告两个种子和等权合并曲线。输出包含 CSV、矢量 PDF 及来源回执。

## Colab 命令

```bash
python scripts/revision/run_e1.py \
  --manifest results/revision/E1/plan/manifest.json \
  --project-root "$CADR_ROOT" --reference "$P2A_REFERENCE" \
  --outputs "$E1_OUTPUTS" --python "$HOPPER_PYTHON" --plot-deps "$E1_PLOT_DEPS"
```

`P2A_REFERENCE` 指向已校验且含 Hopper 101/102 参照的归档目录。图件使用 Matplotlib，依赖目录与 Hopper 的冻结运行环境隔离。评估回执记录单会话结果来源。D-M3a 沿用已归档的 CPU 诊断。
