# Critic 诊断

对训练检查点使用真实示范及在线 Isaac 状态进行离线评估。在线回报为该记录剩余回合的折扣和，因此与自举 Q 的尺度仅供对照。

| 模型与状态组 | 样本 | 记录动作 Q | 当前 Actor Q | 目标 Q-filter 比例 |
|---|---:|---:|---:|---:|
| ddpgbc-scratch-01 online_failed | 980 | -1.461 | -1.447 | 36.8% |
| ddpgbc-scratch-01 demo_approach | 1020 | -1.460 | -1.385 | 0.0% |
| ddpgbc-scratch-01 demo_transport | 180 | -1.321 | -1.086 | 0.0% |
| ddpgbc-scratch-01 demo_hold | 300 | -0.059 | -0.049 | 80.0% |
| ddpgbc-t2-01 online_failed | 196 | -1.244 | -1.225 | 26.5% |
| ddpgbc-t2-01 online_full | 49 | -0.539 | -0.500 | 46.9% |
| ddpgbc-t2-01 demo_approach | 1020 | -1.234 | -1.196 | 0.0% |
| ddpgbc-t2-01 demo_transport | 180 | -1.077 | -1.047 | 50.0% |
| ddpgbc-t2-01 demo_hold | 300 | -0.105 | -0.098 | 80.0% |

ddpgbc-scratch-01 离线 Actor RL/BC 梯度范数 0.245/0.130，余弦 -0.229。
ddpgbc-t2-01 离线 Actor RL/BC 梯度范数 0.137/0.104，余弦 -0.386。

该对照可定位训练后动作漂移和阶段失衡，梯度夹角来自冻结检查点的事后计算。

[逐阶段 Q、动作漂移与实际折扣回报](../../runs/lp2/critic-diagnostics.json)
