# Q-filter 记录

| 训练 | 在线步 | Cycle | Actor 优化 | Critic 优化 | 目标软更新 | Q-filter 均值 |
|---|---:|---:|---:|---:|---:|---:|
| [从头训练](../../runs/lp2/ddpgbc-scratch-01/integrity.json) | 1000 | 100 | 200 | 200 | 100 | 35.0% |
| [T2](../../runs/lp2/ddpgbc-t2-01/integrity.json) | 250 | 50 | 100 | 100 | 50 | 43.8% |

每个 cycle 的在线和示范 Q、损失和激活数均写入该运行的 updates.jsonl。
