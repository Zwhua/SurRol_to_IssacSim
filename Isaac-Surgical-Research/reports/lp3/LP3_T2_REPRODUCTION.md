# LP3 T2 限额复跑

真实环境步 250，learner cycle 50，Actor/Critic Adam 更新分别为 100/100，目标网络 soft update 50。

模型由历史 72411 初始化。0/2/10/20/50/100 次更新节点保留 Actor、Critic、两个目标网络、Normalizer、固定状态动作和计数。LP2 与 LP3 末节点各网络的最大参数差见下表。

| 网络 | 最大绝对差 |
| --- | --- |
| actor | 0.0000000000 |
| actor_target | 0.0000000000 |
| critic | 0.0000000000 |
| critic_target | 0.0000000000 |

[步数和参数变化](../../runs/lp3/t2-reproduction/integrity.json)、[真实批次与 Adam 差分](../../runs/lp3/t2-reproduction/actor_substeps.jsonl)、[与历史 T2 参数比较](../../runs/lp3/t2-equality.json)、[T0 真实状态探针](../../runs/lp3/t2-fixed-probes.json)
