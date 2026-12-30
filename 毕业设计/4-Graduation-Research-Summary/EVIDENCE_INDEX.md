# 实验结论及原始证据索引

统一实验总表的「证据」列以本目录为基准。下表把研究结论连到具体协议、日志、模型和独立推理数据。初始模型、失败模型、逐步轨迹与录像均可在原阶段目录追溯。

| 阶段及结论 | 协议与入口 | 原始证据与模型 |
|---|---|---|
| 前期仿真及典型任务 | [环境与平台](../SurRoL_code/README.md) · [论文十任务](../SurRoL_output_video/任务清单.md) | [环境版本与逐次数据](../非复现工作归档/实验与视频/多随机种子稳定性实验/) |
| 形状匹配板与复合探索 | [方向 A 控制、物理及几何审计](../非复现工作归档/Direction_A/第一阶段_失败基线审计/) | [方向 A 基线](../非复现工作归档/Direction_A/第一阶段_失败基线审计/baseline.json) · [复合场景](../非复现工作归档/实验与视频/复合手术场景/仿真结果.json) |
| 1A 工程链路 PASS | [复现说明](../1A/README.md) · [训练配置](../1A/results/needle_reach_1A_pass/config.json) | [训练摘要及主运行全档](../1A/results/needle_reach_1A_pass/) · [独立推理](../1A/results/needle_reach_1A_pass/trained_inference.json) |
| 1B 纯 DDPG 未达到学习目标 | [协议](../1B/EXPERIMENT_PROTOCOL.md) · [原验收](../1B/FINAL_ACCEPTANCE.md) | [训练日志](../1B/logs/seed_71251/) · [末次验证](../1B/evaluation/seed_71251_step_020000.json) · [模型](../1B/checkpoints/seed_71251/) |
| 1B-HER 单种子诊断 30/30 | [HER 实现](../1B-HER/HER_IMPLEMENTATION_AUDIT.md) · [配置](../1B-HER/EXPERIMENT_CONFIG.json) | [训练与采样记录](../1B-HER/logs/seed_71251/) · [末次验证](../1B-HER/evaluation/seed_71251_step_020000.json) · [模型](../1B-HER/checkpoints/seed_71251/) |
| 1B-Final 三种子 PASS | [协议](../1B-Final/EXPERIMENT_PROTOCOL.md) · [冻结选模](../1B-Final/evaluation/selection.json) | [实际布局核对](../1B-Final/evaluation/test_layout_gate.json) · [两类数据及指标](../1B-Final/evaluation/results.json) · [模型](../1B-Final/checkpoints/) |
| 2A 任务机制与 2B 对照 | [协议](../2-NeedlePick/EXPERIMENT_PROTOCOL.md) · [2A 机制](../2-NeedlePick/TASK_MECHANISM_REPORT.md) | [门槛核验](../2-NeedlePick/evaluation/2a_gate.json) · [评价明细](../2-NeedlePick/evaluation/) · [训练及模型](../2-NeedlePick/logs/) · [检查点](../2-NeedlePick/checkpoints/) |
| 2C BC-only 与 DDPGBC | [协议](../2C-NeedlePick-Demo/EXPERIMENT_PROTOCOL.md) · [仓库方法审计](../2C-NeedlePick-Demo/METHOD_AUDIT.md) | [示范清单](../2C-NeedlePick-Demo/demonstrations/manifest.json) · [训练与对照汇总](../2C-NeedlePick-Demo/evaluation/results.json) · [模型](../2C-NeedlePick-Demo/checkpoints/) |
| 2-Final 两个末次模型通过 | [协议](../2-Final/EXPERIMENT_PROTOCOL.md) · [原 PARTIAL](../2-Final/FINAL_ACCEPTANCE.md) | [终测模型和条件](../2-Final/evaluation/test_plan.json) · [训练及结果](../2-Final/evaluation/results.json) · [模型](../2-Final/checkpoints/) |
| 2D 固定布局检查点选择及退化 | [协议](../2D-Checkpoint/EXPERIMENT_PROTOCOL.md) · [历史诊断](../2D-Checkpoint/HISTORICAL_FAILURE_ANALYSIS.md) | [72413 的 15k](../2D-Checkpoint/evaluation/historical_15000.json) · [72413 的 20k](../2D-Checkpoint/evaluation/historical_20000.json) · [正式结果](../2D-Checkpoint/evaluation/results.json) · [模型](../2D-Checkpoint/checkpoints/) |
| 3A 随机变体与 Oracle | [可行性结论](../3A-RandomLayout/FINAL_DECISION.md) · [源码对照](../3A-RandomLayout/TASK_VARIANT_COMPARISON.md) | [逐布局日志与接口预检](../3A-RandomLayout/evaluation/) · [布局数据](../3A-RandomLayout/evaluation/layouts.csv) |
| 3B 随机抓取 11/30 开发验证 | [协议](../3B-RandomLayout-DDPGBC/EXPERIMENT_PROTOCOL.md) · [成绩](../3B-RandomLayout-DDPGBC/evaluation/results.json) | [示范清单](../3B-RandomLayout-DDPGBC/demonstrations/manifest.json) · [学习日志](../3B-RandomLayout-DDPGBC/logs/seed_73501/) · [原封存清单](../3B-RandomLayout-DDPGBC/configs/sealed_final_layouts.json) · [检查点](../3B-RandomLayout-DDPGBC/checkpoints/) |
| 3C 前缀精确复跑，开发最佳 14/30 | [协议](../3C-RandomLayout-Extension/EXPERIMENT_PROTOCOL.md) · [状态恢复审计](../3C-RandomLayout-Extension/RESUME_AUDIT.md) | [精确复跑](../3C-RandomLayout-Extension/evaluation/prefix_verification.json) · [逐布局结果](../3C-RandomLayout-Extension/evaluation/validation_layouts.csv) · [检查点状态哈希](../3C-RandomLayout-Extension/evaluation/checkpoint_states.json) |
| 3D 独立描述性终测 50/100 | [协议](../3D-Final-Evaluation/EXPERIMENT_PROTOCOL.md) · [冻结模型哈希与归一化](../3D-Final-Evaluation/MODEL_FREEZE_MANIFEST.json) | [四策略逐步记录](../3D-Final-Evaluation/evaluation/) · [终测结果](../3D-Final-Evaluation/evaluation/results.json) · [警告回合复核](../3D-Final-Evaluation/evaluation/constraint_audit.json) |

[关键文件 SHA-256 和阶段文件清单](ARTIFACT_INVENTORY.csv) · [离线一致性核验](AUDIT_RESULTS.json) · [图表索引](THESIS_FIGURE_INDEX.md) · [视频索引](videos/README.md)
