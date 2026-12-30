# LP3 冻结基线

T0 为历史 72411 连续 5 维动作策略与归一化器。T1 为 LP2 监督适配参考。C4-hold 保留分类夹爪及其现有推理接口。T2 和 scratch 分别为 LP2 warm-start 与从头训练的原版 DDPGBC。Oracle 仍由 LP1 的本地仿真任务提供。

重新核验了 598 个冻结工件。差异 0 项。原仓库历史目录与 LP2 快照逐项一致，涵盖 10106 条元数据和 233 个内容哈希。

[模型结构、配置与 SHA-256](../../runs/lp3/models.json)、[冻结清单](../../runs/lp3/baseline-sha256.json)、[最终核验](../../runs/lp3/protection.json)、[T0 闭环复验](../../runs/lp3/t0-repeat-r2/episodes.json)
