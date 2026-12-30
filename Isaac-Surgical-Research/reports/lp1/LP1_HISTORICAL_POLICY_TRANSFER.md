# 固定版历史策略迁移

SHA-256 检查通过。每模型取 20 个历史观测，使用 CPU 比较独立 NumPy 与 PyTorch 前向，Normalizer 输出、Actor 和存档动作逐项验证。六个可用模型的最大动作误差为 8.94e-08。闭环使用同一组 20 个开发种子，关闭探索、梯度和 Oracle。

| 策略 | 接近 | 对准 | 双指 | 约束 | 抬升 | 曾达标 | 末步位置 | 末五步位置 | 完整成功 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [bc](../../runs/lp1/pick-history-01/episodes.json) | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| [ddpg](../../runs/lp1/pick-history-01/episodes.json) | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| [ddpgbc_72411](../../runs/lp1/pick-history-01/episodes.json) | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| [ddpgbc_72412](../../runs/lp1/pick-history-01/episodes.json) | 20/20 | 20/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| [ddpgbc_72413](../../runs/lp1/pick-history-01/episodes.json) | 20/20 | 20/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |
| [her](../../runs/lp1/pick-history-01/episodes.json) | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 | 0/20 |

[冻结清单](../../../2-Final/evaluation/test_plan.json) · [数值日志](../../runs/lp1/frozen-policies/numerics.json)
