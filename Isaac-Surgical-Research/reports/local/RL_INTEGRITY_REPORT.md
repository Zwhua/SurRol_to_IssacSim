# 强化学习完整性

Windows 上的 Isaac Sim 产生状态、动作后状态和奖励。WSL 中的历史 DDPG Agent 执行标准化、Actor 和 Critic 前向、反向、Adam 更新和目标网络软更新。回放保存在 CPU。每次 HER 采样都复核同一回合内的未来索引及重算奖励。完整 50 步轨迹传入回放池，含末步观测。

真实 50 步预检产生 1 次更新。Actor、Critic 最大参数变化分别为 0.001 和 0.001，两个目标网络约为 0.000005。1,000 步短跑产生 400 次更新，四个网络最大参数变化依次为 0.24417、0.32208、0.14868、0.14363。损失通过有限值检查。独立进程用 CPU 重载 Actor 和对应 Normalizer，核对保存时的探针动作，再运行 500 步 Isaac 评价。

冻结的 1B-Final 配置在前 1,000 步以内仅 warm-up。下一完整回合结束时，即第 1,050 步，才会执行第一批训练更新。本地短跑将 warm-up 设为 500 步，保留 batch size 128、40 次更新/回合、future k=4 和历史网络。种子另固定为 42。参考 [短跑配置](../../runs/local/rl-sprint-01/effective_config.json)、[真实轨迹](../../runs/local/rl-sprint-01/steps.jsonl)、[未来采样](../../runs/local/rl-sprint-01/her_update_draws.npz)、[更新日志](../../runs/local/rl-sprint-01/updates.jsonl) 和 [独立重载](../../runs/local/rl-eval-after/integrity.json)。


## 冻结的 PyBullet Actor

历史种子 71254 的 5,000 步检查点通过 SHA-256 对照。使用 30 个历史开发回合初态，独立 float32 NumPy 计算与历史 PyTorch CPU 输出的最大差为 Normalizer 4.407×10⁻⁶、Actor 1.491×10⁻⁶。历史存档动作与原版 CPU Agent 一致。原始 Actor 与 Normalizer 进一步在独立 Isaac 进程上运行同组 10 个开发种子，Ever 10/10、Final 和 Hold5 均 9/10。推理关闭探索、更新和 Oracle。

[数值对照](../../runs/local/historical-numerics/numerics.json) · [Isaac 策略轨迹](../../runs/local/rl-eval-historical/steps.jsonl)

