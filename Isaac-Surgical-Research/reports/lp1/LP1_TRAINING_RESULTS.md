# NeedlePick 学习结果

## BC-only

在线 0 步，更新记录 2000 次，用时 6.74 秒。
[完整性统计](../../runs/lp1/pick-bc-01/integrity.json) · [逐次更新](../../runs/lp1/pick-bc-01/updates.jsonl)

| 策略 | 接近 | 对准 | 双指 | 约束 | 抬升 | 曾达标 | 末步位置 | 末五步位置 | 完整成功 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [isaac_bc](../../runs/lp1/pick-bc-eval-01/episodes.json) | 20/20 | 20/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |

## DDPG/HER

在线 1000 步，更新记录 200 次，用时 287.72 秒。
本地独立预热 750 步。batch size 128、future k=4、每完整回合 40 次更新。
[完整性统计](../../runs/lp1/pick-her-sprint-01/integrity.json) · [逐次更新](../../runs/lp1/pick-her-sprint-01/updates.jsonl)
独立 Isaac 评价完整成功 0/20。

## DDPGBC

状态 BLOCKED。启动前连续三次可用物理内存低于 1 GiB。该次未启动 Kit，DDPGBC 环境步和更新数均为 0。


1,000 步 DDPG/HER 训练包含 200 次 Actor 更新、200 次 Critic 更新和 200 次目标网络更新。Actor、Critic、目标 Actor、目标 Critic 的最大权重变化依次为 0.07388、0.07973、0.03060、0.03619。模型可独立加载，闭环完整成功为 0/20。未经 5,000 或 20,000 步实验，不能判断更长预算的表现。已保存模型和 Normalizer，完整可恢复训练状态未验收。

[独立推理](../../runs/lp1/pick-her-eval-01/integrity.json) · [DDPGBC 启动前资源采样](../../runs/lp1/ddpgbc-memory-gate.json)
