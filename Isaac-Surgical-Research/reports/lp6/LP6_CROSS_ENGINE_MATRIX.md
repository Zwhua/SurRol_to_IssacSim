# 三任务的跨平台比较

A 为 Bullet→Bullet，B 为 Bullet→Isaac，C 为 Isaac→Isaac，D 为监督适配，E 为 RL 微调，F 为反向迁移。

## Reach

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

D NOT_RUN。E NOT_RUN。F NOT_RUN

## Fixed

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

F NOT_RUN

## Org

| 组 | 模型 | 方法 | 数据 | 成功 | 独立工况数 | 成本 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | M0 | DDPGBC | Bullet 历史封存 | 50/100 | 100 | 30000 步拓展 | 3D-Final-Evaluation/evaluation/trained.json |
| 控制 | Random | 随机 | Isaac 开发 | 0/30 | 30 | 0 | runs/lp4/development/episodes.jsonl |
| 控制 | Oracle | 规则 | Isaac 开发 | 29/30 | 30 | 0 | runs/lp4/development/episodes.jsonl |
| B | M0 | DDPGBC | Isaac 开发 | 13/30 | 30 | 30000 步拓展 | runs/lp4/policies/episodes.jsonl |
| C | 连续 BC | BC | Isaac 开发 | 0/30 | 30 | 1200 条训练动作 | runs/lp4/bc-evaluation/episodes.jsonl |
| C | 分类 BC | BC | Isaac 开发 | 0/30 | 30 | 1200 条训练动作 | runs/lp4/bc-evaluation/episodes.jsonl |
| C | 纠正 BC | BC | Isaac 开发 | 0/30 | 30 | 5 个纠正布局 | runs/lp4/correction-evaluation/episodes.jsonl |
| C | DDPG/HER | DDPG/HER | Isaac 开发 | 0/5 | 5 | 1000 环境步 | runs/lp4/rl-evaluation/episodes.jsonl |
| D | M1 | 监督适配 | Isaac 开发 | 20/30 | 30 | 24 布局、1200 条动作、100 次更新 | runs/lp5/phase1-1/episodes.jsonl |
| B | M0 | DDPGBC | Isaac 封存探索 | 12/30 | 30 | 历史 30000 步拓展 | runs/lp6/org-layout-results.json |
| D | M1 | 监督适配 | Isaac 封存探索 | 14/30 | 30 | 1200 条动作、100 次更新 | runs/lp6/org-layout-results.json |

E NOT_RUN。F NOT_RUN
