# NeedleReach 统一评价

| 组 | 模型 | 方法 | 数据 | 成功 | 独立工况数 | 成本 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 71254 | DDPG/HER | Bullet 历史测试 | 100/100 | 100 | 历史选中检查点 | 1B-Final/evaluation/test_trained_71254.json |
| 控制 | Random | 随机 | Isaac 开发 | 0/10 | 10 | 0 | runs/local/reach-dev-01/episodes.json |
| 控制 | Oracle | 规则 | Isaac 开发 | 10/10 | 10 | 0 | runs/local/reach-dev-01/episodes.json |
| B | 71254 | DDPG/HER | Isaac 开发 | 9/10 | 10 | 同一历史检查点 | runs/local/rl-eval-historical/episodes.json |
| C | Isaac1000 | DDPG/HER | Isaac 开发 | 0/10 | 10 | 1000 环境步 | runs/local/rl-eval-after/episodes.json |
| C | Isaac5000 | DDPG/HER | Isaac 开发 | 10/10 | 10 | 5000 环境步 | runs/local/rl-eval-5000/episodes.json |
| B | 71254 | DDPG/HER | Isaac 新独立工况 | 10/10 | 10 | 历史检查点 | runs/lp6/secondary-results.json |
| C | Isaac5000 | DDPG/HER | Isaac 新独立工况 | 10/10 | 10 | 5000 环境步 | runs/lp6/secondary-results.json |
| 控制 | Oracle | 规则 | Isaac 新独立工况 | 10/10 | 10 | 0 | runs/lp6/secondary-results.json |

源测试与 Isaac 新工况使用不同布局集。新工况按三策略共享种子运行，末端状态、目标坐标及首次达到步的原始记录已归档。

| 新工况模型 | n | Ever | Final | Hold5 | 平均末距 mm | 平均回报 | 首次到达步中位 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 71254 | 10 | 10 | 10 | 10 | 2.631 | -5.5 | 6.0 |
| Isaac5000 | 10 | 10 | 10 | 10 | 1.861 | -5.5 | 6.0 |
| Oracle | 10 | 10 | 10 | 10 | 1.979 | -17.9 | 18.0 |

[独立评价记录](../../runs/lp6/secondary-results.json)
