# LP3 原版 DDPGBC 实现审计

既有论文的物理事件划分、固定布局分组和 Q-filter 对照作为研究参照。对现有论文与归档文本检索后，未定位独立的 TD3BC 与 TD/MC 校准原始记录。

Actor 损失由在线 Critic 的 −Q、动作平方正则以及示范批的 5 倍门控动作 MSE 组成。源码的 norm_dist 返回负的归一化平方距离，外层负号将它还原成正损失。Q-filter 比较同一个目标 Critic 对示范动作和当前 Actor 动作的估值，示范估值大于或等于当前动作时启用。目标 Actor 只为 TD 自举提供下一动作。

Critic 使用 MSE 拟合裁剪到 [−100, 0] 的 r+0.99Q′(s′,π′(s′))。原采样路径返回 done，但 Critic 更新调用没有传入 done。在线池和示范池按顺序各更新一次 Critic 和 Actor，每轮结束对两个目标网络各软更新一次，τ=0.005。原跑每个池用 HER future，k=4，依照重标目标和下一 achieved_goal 重算 5 mm 稀疏奖励。离线 C 实验使用原始真实目标和奖励来保留标签语义。

warm-start Actor 与历史 72411 张量逐项相等，初始目标 Actor 同步。T2 的 Adam 从新建状态开始。训练探索值与动作通过同一物理接口限制在 [−1, 1]，独立推理使用 tanh。重跑的 Actor 观测钩子在每次 Actor step 前后断言 Critic 参数完全相同。

LP2 两个失败策略使用各自的冻结模型。种子 621101 的整条动作序列最大差 0.31579，两者均未接近、未建立约束，针几乎静止，因此得到相同的约 38.23 mm 和 −50。

[独立动作及针轨迹核对](../../runs/lp3/implementation.json)、[两套 replay](../../runs/lp3/t2-reproduction/replay-layout.json)、[生效配置](../../runs/lp3/t2-reproduction/effective_config.json)、[论文物理诊断与行为克隆原文索引](../../runs/lp3/thesis-literature.txt)
