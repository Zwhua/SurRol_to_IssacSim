# 训练与独立策略评估

| 运行 | 环境步 | 更新 | 用时 | 环境步/s |
|---|---:|---:|---:|---:|
| [rl-sprint-01](../../runs/local/rl-sprint-01/integrity.json) | 1000 | 400 | 67.84 s | 14.74 |
| [rl-extended-01](../../runs/local/rl-extended-01/integrity.json) | 5000 | 3600 | 367.34 s | 13.61 |

| 策略 | Ever | Final | Hold5 | 平均末距 | 平均回报 |
|---|---:|---:|---:|---:|---:|
| [Random](../../runs/local/reach-dev-02/episodes.json) | 0/10 | 0/10 | 0/10 | 60.95 mm | -50.00 |
| [Oracle](../../runs/local/reach-dev-02/episodes.json) | 10/10 | 10/10 | 10/10 | 1.95 mm | -16.60 |
| [Actor init](../../runs/local/rl-eval-before/episodes.json) | 0/10 | 0/10 | 0/10 | 77.78 mm | -50.00 |
| [Actor 1k](../../runs/local/rl-eval-after/episodes.json) | 0/10 | 0/10 | 0/10 | 42.83 mm | -50.00 |
| [Actor 5k](../../runs/local/rl-eval-5000/episodes.json) | 10/10 | 10/10 | 10/10 | 1.84 mm | -5.10 |
| [Frozen Bullet actor](../../runs/local/rl-eval-historical/episodes.json) | 10/10 | 9/10 | 9/10 | 2.38 mm | -5.60 |

各策略的评估使用相同的 10 个开发种子。Actor 在独立进程加载，关闭噪声和梯度更新。结果来自单个训练种子。

[训练曲线](../../figures/local/training_curves.png) · [成功率](../../figures/local/policy_success.png)

5,000 步从相同种子和配置重新运行。前 1,000 条交互与 400 条优化更新逐条一致，之后在同一进程继续至 5,000 步。Actor 从初始平均末距 77.78 mm 改善至 1,000 步的 42.83 mm，再到 5,000 步的 1.84 mm。短跑期间没有成功回合，5,000 步独立评价的末步成功率和末五步保持均达到 10/10。[前缀复验](../../runs/local/rl-extended-01/prefix_verification.json)
