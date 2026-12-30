# LP5 Teacher-forced 与真实访问状态

| 模型 | 状态来源 | 布局 | 闭爪召回 | 有闭爪输出回合 | 首次中位 | 夹爪准确率 |
| --- | --- | --- | --- | --- | --- | --- |
| BC | train | 24 | 0.947 | 24 | 33.0 | 0.980 |
| BC | validation | 6 | 0.952 | 6 | 31.0 | 0.980 |
| BC | closed_loop_shadow | 30 | — | 2 | 34.5 | 0.995 |
| BC-classifier | train | 24 | 0.947 | 24 | 33.0 | 0.980 |
| BC-classifier | validation | 6 | 0.952 | 6 | 31.0 | 0.980 |
| BC-classifier | closed_loop_shadow | 30 | — | 0 | — | 1.000 |

示范域使用日志中的原始动作。真实访问域对原 Oracle 航点进行独立推进并生成 shadow 标签，没有修改原自主轨迹或把该标签解释为唯一可行的恢复动作。

[XYZ、yaw、切换窗和针 yaw 分桶误差](../../runs/lp5/bc-diagnosis.json)
