# 仓库 HER 实现核查

- 本地 rl/configs/agent/ddpg.yaml 配置 her/future/k=4、每回合 40 次更新。RLTrainer._setup_buffer() 将 get_buffer_sampler() 返回的 HERSampler 传给 HerReplayBuffer 和 DDPG。原始 train.yaml 默认 ddpgbc 且标准入口会初始化示范缓冲。本实验接入已有 DDPG、真实在线回放和 HER。
- HerReplayBuffer 按完整回合保存。每个回合包含 51 个观测和实际达成目标，以及 50 个期望目标、动作及 done。抽样均匀选择已入池回合和动作下标 t，以 1−1/(1+4)=0.8 的概率选择同回合 t+1…50 的真实达成目标，替换样本的 g。状态、动作和实际下一状态沿用同一条转移。仓库对整个 batch 用 compute_reward(ag_next, g, None) 重算奖励，保持超时标志。
- 实际达成目标为 PSM 末端世界坐标，原任务期望目标为针标记上方 5 mm。单位为 Bullet 世界坐标，除以缩放因子 5 得物理米。7 维观测不含期望目标字段，3 维 g 独立传入 Actor 与 Critic。训练前后状态输入使用同一个重标记目标。批量 compute_reward 支持本任务，阈值为 0.025 Bullet 单位（5 mm）。
- 仓库 BaseAgent.update_normalizer() 从最新完整回合再抽样 50 条，更新观测和目标的裁剪及归一化统计。BaseAgent.get_samples() 取回 done，仓库 DDPG.update_critic() 用 r+γQ_target 的截断值做回归，沿用仓库无 done 掩码的计算。达标不终止。本任务仅在第 50 步因 TimeLimit 截断。
- 对照论文 III-C、IV-A 和图 5。原论文以 NeedleReach 验证 HER，目标容差 0.5 cm，50 步目标回合，报告 3 个种子且每个 epoch 40 回合，训练使用多个独立环境和共享回放。本项目使用本地 NeedleReachRL-v0 单环境和独立固定布局。核对了官方 SR-VPPV 分支的回放实现和 DDPG 默认配置。
  [论文](https://arxiv.org/html/2108.13035) · [官方 HER 代码](https://raw.githubusercontent.com/med-air/SurRoL/SR-VPPV/Benchmark/state_based/rl/modules/replay_buffer.py) · [官方 DDPG 配置](https://raw.githubusercontent.com/med-air/SurRoL/SR-VPPV/Benchmark/state_based/rl/configs/agent/ddpg.yaml)
