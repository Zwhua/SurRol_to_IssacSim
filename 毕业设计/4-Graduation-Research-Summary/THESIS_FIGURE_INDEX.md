# 论文图表索引

示意图依据接口与实验协议绘制。实测图沿用原归档 PDF，数值数据见 [统一总表](EXPERIMENT_MASTER_TABLE.csv) 与各行原始出处。图号可按论文排版调整。

| 图表 | 论文用途与数据口径 | 原始出处 |
|---|---|---|
| [01 SurRoL 系统结构](figures/01_surrol_architecture.pdf) | PSM、ECM、物理与任务接口示意 | [仓库平台](../SurRoL_code/上游项目说明.md) · [论文](../paper/仿真平台SurRoL.pdf) |
| [02 强化学习仿真交互](figures/02_rl_simulation_interaction.pdf) | 区分训练交互、优化与冻结推理 | [1A 证据](../1A/README.md) |
| [03 方法关系](figures/03_method_relationship.pdf) | DDPG、HER、BC 与 DDPGBC 的数据和更新关系 | [方法核查](../2C-NeedlePick-Demo/METHOD_AUDIT.md) |
| [18 项脚本试验表](figures/多任务脚本实验表.md) | 各 20 轮，指标按历史任务定义 | [原始任务统计](../非复现工作归档/实验与视频/多随机种子稳定性实验/统计结果.json) |
| [04 到达学习曲线](figures/04_reach_learning.pdf) | 三种子，开发布局用于训练过程诊断 | [训练报告](../1B-Final/TRAINING_REPORT.md) |
| [05 到达封存对照](figures/05_reach_formal_success.pdf) | 100 个实际不同布局，每策略 100 轮 | [逐策略结果](../1B-Final/evaluation/results.json) |
| [06 固定抓取方法对照](figures/06_fixed_method_comparison.pdf) | 每策略 30 轮，实际一个布局，训练数据与更新次数不同 | [2C 原表](../2C-NeedlePick-Demo/COMPARISON_REPORT.md) |
| [07 固定抓取正式结果](figures/07_fixed_formal_success.pdf) | 2-Final 每策略 100 轮，实际一个布局 | [固定正式数据](../2-Final/evaluation/results.json) |
| [08 72413 策略退化](figures/08_fixed_checkpoint_regression.pdf) | 15,000 对 20,000 步，独立回放轨迹 | [历史复核](../2D-Checkpoint/HISTORICAL_FAILURE_ANALYSIS.md) |
| [09 随机任务航点](figures/09_org_waypoint_comparison.pdf) | 同种子不同入口的失效与成功 | [逐步失效证据](../3A-RandomLayout/ORACLE_FAILURE_ANALYSIS.md) |
| [10 多布局完整学习曲线](figures/10_random_grasp_learning.pdf) | 同种子 0–30,000 步，验证每节点 30 个布局 | [预算扩展逐布局](../3C-RandomLayout-Extension/evaluation/validation_layouts.csv) |
| [11 多布局终测阶段](figures/11_sealed_stage_completion.pdf) | 全部四组各 100 个封存布局 | [逐布局数据](../3D-Final-Evaluation/evaluation/per_layout.csv) |
| [12 封存成功率和区间](figures/12_sealed_success.pdf) | 完整保持，Wilson 95% 描述性区间 | [最终评价](../3D-Final-Evaluation/FINAL_EVALUATION_REPORT.md) |
| [13 最终误差](figures/13_sealed_final_error.pdf) | 100 布局全分布，含失败回合 | [最终误差数据](../3D-Final-Evaluation/evaluation/per_layout.csv) |
| [14 针位姿与目标布局](figures/14_sealed_layouts.pdf) | 30,000 步冻结策略，100 个封存布局 | [布局清单](../3D-Final-Evaluation/TEST_LAYOUT_MANIFEST.json) |
| [15 封存失败阶段分布](figures/15_sealed_failure_stages.pdf) | DDPGBC 未完成的 50 个布局，占完整终测 100 个布局的一半 | [失败明细](../3D-Final-Evaluation/FAILURE_ANALYSIS.md) |
| [三个核心实验综合对照](figures/三个核心实验对照.md) | 逐任务列评价单位、条件、通过情况与统计范围 | [阶段验收](FINAL_PROJECT_ACCEPTANCE.md) |
