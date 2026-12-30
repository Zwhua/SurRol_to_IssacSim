# LP4 历史模型与数值迁移

真实 Org3B 模型来自 3B/3C 的 DDPGBC 训练。BC、DDPG 和 DDPG/HER 的冻结 Org3B 模型未定位，见历史清单。正式历史比较使用 3D 冻结的 trained 30k。

| 模型 | 冻结来源 | 最大动作误差 | 状态 |
| --- | --- | --- | --- |
| initial | 3B-RandomLayout-DDPGBC/checkpoints/seed_73501/step_000000.pt | 7.45e-08 | PASS |
| trained | 3C-RandomLayout-Extension/checkpoints/seed_73501/step_030000.pt | 3.58e-07 | PASS |

[权重、校验和与历史成绩来源](../../runs/lp4/historical-models.json)
