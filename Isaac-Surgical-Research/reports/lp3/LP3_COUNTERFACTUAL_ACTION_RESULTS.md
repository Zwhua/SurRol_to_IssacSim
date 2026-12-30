# LP3 同状态动作配对

记录 85 条实际分支，30 条同时满足物理重放阈值与预定阶段。每组保存原始 reset、控制前缀、位置/速度、手爪、接触、约束和物理误差。T0 重复分支提供噪声尺度。每个比较从同一前缀恢复，单步候选后继续用 T0 至原定回合结束。

Oracle 单步使用与实际阶段对应的原 Oracle waypoint。保持沿用运输末段 waypoint。设为 tie 的回报差不超过 max(0.05, 同锚点两次 T0 尾回报差)。阶段不符或重放误差越界的记录保留原始值并排除出放行统计。补采的固定布局运输/保持使用同一布局聚类，不增加独立布局计数。

固定布局补采有 10 条原始锚点索引误用了 Oracle waypoint 的编号。汇总根据各分支的不可变 reset seed 恢复锚点，原始日志与回报保持原样。

| 锚点 | 计划阶段 | 实际阶段 | T0 重复差 | 可靠分支数 | 各分支 G/完整成功 |
| --- | --- | --- | --- | --- | --- |
| 0 | approach | approach | 0.000 | 5 | T0 -38.888/0, T0-repeat -38.888/0, Oracle -38.888/0, T2 -38.888/0, perturb -38.888/0 |
| 1 | approach | approach | 0.000 | 5 | T0 -38.271/0, T0-repeat -38.271/0, Oracle -38.271/0, T2 -38.271/0, perturb -38.271/0 |
| 2 | approach | approach | 0.000 | 5 | T0 -37.018/0, T0-repeat -37.018/0, Oracle -37.018/0, T2 -37.018/0, perturb -37.018/0 |
| 3 | close | close | 0.000 | 5 | T0 -36.381/0, T0-repeat -36.381/0, Oracle -8.648/1, T2 -6.793/1, perturb -4.901/1 |
| 4 | close | close | 0.000 | 5 | T0 -35.739/0, T0-repeat -35.739/0, Oracle -35.739/0, T2 -35.739/0, perturb -35.739/0 |
| 5 | close | close | 0.000 | 5 | T0 -35.090/0, T0-repeat -35.090/0, Oracle -35.090/0, T2 -35.090/0, perturb -35.090/0 |
| 6 | transport | approach | 0.000 | 0 | T0 -34.434/0, T0-repeat -34.434/0, Oracle -34.434/0, T2 -31.011/0, perturb -34.434/0 |
| 7 | transport | approach | 0.000 | 0 | T0 -33.772/0, T0-repeat -33.772/0, Oracle -33.772/0, T2 -33.772/0, perturb -33.772/0 |
| 8 | transport | approach | 0.000 | 0 | T0 -33.103/0, T0-repeat -33.103/0, Oracle -33.103/0, T2 -33.103/0, perturb -33.103/0 |
| 9 | hold | approach | 0.000 | 0 | T0 -13.994/0, T0-repeat -13.994/0, Oracle -13.994/0, T2 -13.994/0, perturb -13.994/0 |
| 10 | hold | approach | 0.000 | 0 | T0 -8.648/0, T0-repeat -8.648/0, Oracle -8.648/0, T2 -8.648/0, perturb -8.648/0 |
| 11 | hold | approach | 0.000 | 0 | T0 -3.940/0, T0-repeat -3.940/0, Oracle -3.940/0, T2 -3.940/0, perturb -3.940/0 |
| 100 | transport | transport | 0.000 | 0 | T0 -1.990/1, T0-repeat -1.990/1, Oracle -1.990/1, T2 -1.990/1, perturb -1.990/1 |
| 101 | transport | approach | 0.000 | 0 | T0 -33.103/0, T0-repeat -33.103/0, Oracle -33.103/0, T2 -33.103/0, perturb -33.103/0 |
| 102 | hold | approach | 0.000 | 0 | T0 -13.994/0, T0-repeat -13.994/0, Oracle -13.994/0, T2 -13.994/0, perturb -13.994/0 |
| 103 | hold | approach | 0.000 | 0 | T0 -8.648/0, T0-repeat -8.648/0, Oracle -8.648/0, T2 -8.648/0, perturb -8.648/0 |
| 104 | hold | approach | 0.000 | 0 | T0 -3.940/0, T0-repeat -3.940/0, Oracle -3.940/0, T2 -3.940/0, perturb -3.940/0 |

[扰动配对的原始状态与后续回报](../../runs/lp3/paired/branches.jsonl)、[按锚点比较](../../runs/lp3/paired-audit.json)、[回报逐步重算与原始行号](../../runs/lp3/paired-step-index.json)、[重放与 tie 阈值](../../configs/lp3/protocol.json)
