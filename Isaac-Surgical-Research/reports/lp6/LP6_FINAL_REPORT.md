# SurRoL–Isaac 三任务统一评价

三个任务均具有真实原生 Isaac 工程运行证据。历史策略迁移具有任务和模型依赖性。开发中 Reach 的历史策略 9/10，固定 72411 20/20，随机 M0 13/30。

封存探索配对 30/30。M0 12/30，M1 14/30，保持 8/12，恢复 6/18，遗忘 4，净变化 2。

本地学习方面，Reach 的 5,000 步 DDPG/HER 在历史开发工况为 10/10，固定 C4-hold 行为克隆为 19/20，固定从头强化学习和随机从头 BC 的结果见统一矩阵。强化学习退化、Critic 排序证据与物理标定边界见机制与局限报告。

封存探索的精确配对差异为 +6.7%，双侧 McNemar p=0.754。观测到小幅净增和遗忘，泛化收益仍不确定。

| 组 | 模型 | 方法 | 数据 | 成功 | 独立工况数 | 成本 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B | 72411 | DDPGBC | Isaac 独立合法小扰动 | 3/20 | 20 | 历史检查点 | runs/lp6/secondary-results.json |
| B | 72412 | DDPGBC | Isaac 独立合法小扰动 | 9/20 | 20 | 历史检查点 | runs/lp6/secondary-results.json |
| C | C4-hold | 改进 BC | Isaac 独立合法小扰动 | 3/20 | 20 | 1000 次更新、143 条新恢复标签 | runs/lp6/secondary-results.json |
| 控制 | Oracle | 规则 | Isaac 独立合法小扰动 | 20/20 | 20 | 0 | runs/lp6/secondary-results.json |
| D | T1 | 监督适配 | Isaac 独立合法小扰动 | 14/20 | 20 | 1500 条动作、100 次更新 | runs/lp6/secondary-results.json |
| B | 71254 | DDPG/HER | Isaac 新独立工况 | 10/10 | 10 | 历史检查点 | runs/lp6/secondary-results.json |
| C | Isaac5000 | DDPG/HER | Isaac 新独立工况 | 10/10 | 10 | 5000 环境步 | runs/lp6/secondary-results.json |
| 控制 | Oracle | 规则 | Isaac 新独立工况 | 10/10 | 10 | 0 | runs/lp6/secondary-results.json |

[逐项验收](STAGE_LP6_ACCEPTANCE.md) · [封存配对](LP6_PAIRED_COMPARISON.md) · [跨平台矩阵](LP6_CROSS_ENGINE_MATRIX.md) · [机制](LP6_MECHANISM_SYNTHESIS.md) · [局限](LP6_RESEARCH_LIMITATIONS.md) · [机器汇总](../../runs/lp6/summary.json)
