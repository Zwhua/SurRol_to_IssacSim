# LP3 真实价值数据和分组切分

数据从完整 50 步且有截断标记的真实 Isaac 回合重建。T0 的采集使用冻结 72411，关闭探索与训练。原固定布局的重复回合共享一组，按物理前置扰动分组保留验证集。训练和验证的布局与轨迹签名均做不交叉检查，采样给每个训练布局相同的期望权重。LP1/LP2 其他行为策略保留独立参考标签。

| 子集 | 行为 | 完整轨迹 | 成功轨迹 | 布局组 | 轨迹签名 |
| --- | --- | --- | --- | --- | --- |
| reference | C4-hold | 20 | 19 | 1 | 18 |
| reference | Oracle | 30 | 30 | 1 | 2 |
| reference | T1 | 20 | 20 | 1 | 6 |
| reference | T2 | 20 | 0 | 1 | 2 |
| reference | scratch | 20 | 0 | 1 | 2 |
| train | T0 | 23 | 21 | 4 | 5 |
| validation | T0 | 2 | 0 | 2 | 2 |

[分组、事件覆盖、跳过记录](../../runs/lp3/value-manifest.json)、[逐步真实标签](../../runs/lp3/value-transitions.jsonl)、[预设数据预算和划分](../../configs/lp3/protocol.json)
