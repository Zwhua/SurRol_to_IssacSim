# 固定 NeedlePick 统一评价

| 组 | 模型 | 方法 | 数据 | 成功 | 独立工况数 | 成本 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | BC | BC | Bullet 固定重复 | 0/100 | 1 | 历史检查点 | 2-Final/evaluation/test_bc.json |
| A | 72411 | DDPGBC | Bullet 固定重复 | 100/100 | 1 | 历史检查点 | 2-Final/evaluation/test_ddpgbc_72411.json |
| A | 72412 | DDPGBC | Bullet 固定重复 | 100/100 | 1 | 历史检查点 | 2-Final/evaluation/test_ddpgbc_72412.json |
| 控制 | Random | 规则 | Isaac 开发 | 0/20 | 1 | 固定布局重复 | runs/lp1/pick-dev-01/episodes.json |
| 控制 | Oracle | 规则 | Isaac 开发 | 20/20 | 1 | 固定布局重复 | runs/lp1/pick-dev-01/episodes.json |
| B | BC | BC | Isaac 开发 | 0/20 | 1 | 固定布局重复 | runs/lp1/pick-history-01/episodes.json |
| B | 72411 | DDPGBC | Isaac 开发 | 20/20 | 1 | 固定布局重复 | runs/lp1/pick-history-01/episodes.json |
| B | 72412 | DDPGBC | Isaac 开发 | 0/20 | 1 | 固定布局重复 | runs/lp1/pick-history-01/episodes.json |
| D | T1 | 监督适配 | Isaac 开发 | 20/20 | 1 | 1500 条动作、100 次更新 | runs/lp2/eval-t1-01/episodes.json |
| E | T2 | DDPGBC 微调 | Isaac 开发 | 0/20 | 1 | 250 环境步 | runs/lp2/eval-ddpgbc-t2-01/episodes.json |
| C | C4-hold | 改进 BC | Isaac 开发 | 19/20 | 1 | 1000 次更新、143 条新恢复标签 | runs/lp2/eval-c4-hold-01/episodes.json |
| C | DDPG/HER | DDPG/HER | Isaac 开发 | 0/20 | 1 | 1000 环境步 | runs/lp1/pick-her-eval-01/episodes.json |
| C | DDPGBC | DDPGBC | Isaac 开发 | 0/20 | 1 | 1000 环境步 | runs/lp2/eval-ddpgbc-scratch-01/episodes.json |
| B | 72411 | DDPGBC | Isaac 独立合法小扰动 | 3/20 | 20 | 历史检查点 | runs/lp6/secondary-results.json |
| B | 72412 | DDPGBC | Isaac 独立合法小扰动 | 9/20 | 20 | 历史检查点 | runs/lp6/secondary-results.json |
| C | C4-hold | 改进 BC | Isaac 独立合法小扰动 | 3/20 | 20 | 1000 次更新、143 条新恢复标签 | runs/lp6/secondary-results.json |
| 控制 | Oracle | 规则 | Isaac 独立合法小扰动 | 20/20 | 20 | 0 | runs/lp6/secondary-results.json |
| D | T1 | 监督适配 | Isaac 独立合法小扰动 | 14/20 | 20 | 1500 条动作、100 次更新 | runs/lp6/secondary-results.json |

固定重复仅代表单一布局的重复运行。独立小扰动按 LP2 协议使用两步合法动作，之后对同一 50 步完整成功判据求值。LP2 五布局历史扰动 T0 1/5、T1 3/5、T2 0/5。

| 相对 72411 | 实际配对 | 72411 完整成功 | 对照完整成功 | 恢复 | 遗忘 |
| --- | --- | --- | --- | --- | --- |
| Oracle | 20 | 3 | 20 | 17 | 0 |
| 72412 | 20 | 3 | 9 | 6 | 0 |
| T1 | 20 | 3 | 14 | 11 | 0 |
| C4-hold | 20 | 3 | 3 | 3 | 3 |

[独立评价记录](../../runs/lp6/secondary-results.json)
