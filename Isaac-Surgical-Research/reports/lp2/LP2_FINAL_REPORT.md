# LP2 总结

| 阶段 | 状态 | 结论 |
|---|---|---|
| LP2-A1 | PASS | LP1 文件和历史关键哈希校验 |
| LP2-A2 | PASS | 分阶段真实资源审计及保护门 |
| LP2-B | PASS | 教师强制、闭环差异与隔离干预 |
| LP2-C1 | PASS | 自主闭爪和真实约束一级门 |
| LP2-C2 | PASS | 原版完整成功二级门 |
| LP2-D1 | PASS | 在线数据与联合更新 |
| LP2-D2 | PASS | 已独立实测，从头训练策略完整成功为 0/20 |
| LP2-D3 | NOT_RUN | 修复 BC 能力保持 |
| LP2-E | PASS | 72411 更新副本和冻结评价 |
| LP2-F | PASS | 已实际评价模型的统一对照 |
| FORCE | NOT_RUN | 独立约束力标定 |
| RESUME | NOT_RUN | 完整状态恢复 |
| GRAPHICS | BLOCKED | 原有 D3D12 限制 |
| SAFE | PASS | LP1 与原毕设保护 |

[闭爪诊断](LP2_BC_FAILURE_DIAGNOSIS.md) · [BC 消融](LP2_BC_ABLATION_RESULTS.md) · [原版 DDPGBC 链路](LP2_DDPGBC_INTEGRITY.md) · [历史微调](LP2_HISTORICAL_FINETUNING.md) · [资源实测](LP2_RESOURCE_BENCHMARK.md)

闭爪与保持修复的最终分类 Actor 完整成功为 19/20。训练使用 12 个真实持针纠正回合和 143 条 Oracle 动作，增加 1,000 次 BC 更新。独立评价只使用模型的运动回归与夹爪分类输出。

低资源 DDPGBC 的从头训练完成 1,000 步、100 个联合 cycle，Actor 和 Critic 各优化 200 次，实际策略完整成功 0/20。72411 的监督副本保住 20/20，扰动诊断由 T0 的 1/5 增至 T1 的 3/5。DDPGBC 微调副本为 0/20，扰动为 0/5。联合更新的工程验证通过，从头策略和 T2 的完整任务表现没有通过。

校验了 391 个冻结工件，异常为 0 项。LP1 后与 LP2 后历史文件保护清单匹配。所有真实场景可视化是离线轨迹图。

[最终 Actor](../../runs/lp2/c4_hold/actor.pt) · [最终 Actor 验证](../../runs/lp2/eval-c4-hold-01/episodes.json) · [模型 SHA-256](../../runs/lp2/lp2-model-sha256.json) · [最终策略轨迹](../../videos/lp2/c4_hold_repair.mp4)

