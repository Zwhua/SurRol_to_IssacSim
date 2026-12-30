# 原版 DDPGBC 工程链路

每 cycle 对在线批和示范批分别优化一次 Critic 和 Actor，再软更新两个目标网络。Q-filter 使用目标 Critic 的示范价值和当前 Actor 动作的估值。本轮在线池只存真实 Isaac 在线转移，和历史混合池预填策略有区别。示范池保留 1,500 条转移。两池容量受预算限制，采用 float32。

| 训练 | 在线步 | Cycle | Actor 优化 | Critic 优化 | 目标软更新 | Q-filter 均值 |
|---|---:|---:|---:|---:|---:|---:|
| [从头训练](../../runs/lp2/ddpgbc-scratch-01/integrity.json) | 1000 | 100 | 200 | 200 | 100 | 35.0% |
| [T2](../../runs/lp2/ddpgbc-t2-01/integrity.json) | 250 | 50 | 100 | 100 | 50 | 43.8% |
