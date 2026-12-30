# 研究工作与主要贡献

1. **完成状态仿真平台复现和操作任务整理。** 配置 SurRoL 与 PyBullet 独立环境，整理 PSM、双臂任务和 ECM 任务入口，保留脚本演示和 18 个任务实现的 360 轮逐次数据。通过航点、碰撞、接触和物体结果关联操作失败。 [前期逐次实验](../非复现工作归档/实验与视频/多随机种子稳定性实验/实验报告.md)
2. **建立可追溯的真实强化学习证据链。** 将真实转移与 HER 样本、专家示范和冻结推理分别存档，核对模型参数变化、Q 梯度和检查点加载，并按实际初态审计布局数。 [1A 工程结果](../1A/README.md) · [2C 方法核查](../2C-NeedlePick-Demo/METHOD_AUDIT.md)
3. **完成由到达到固定抓取的对照研究。** 统一同任务的冻结推理条件，记录 DDPG、HER、BC 和 DDPGBC 的实际表现，保留 72413 的失效及早期成功检查点，分别检验末次模型与按开发验证选中的模型。 [到达封存测评](../1B-Final/EVALUATION_REPORT.md) · [固定抓取诊断](../2C-NeedlePick-Demo/COMPARISON_REPORT.md) · [退化复核](../2D-Checkpoint/HISTORICAL_FAILURE_ANALYSIS.md)
4. **完成多布局抓取的物理机制核查与独立能力估计。** 定位原随机变体 Oracle 的闭爪前航点停滞，验证仓库 org 路线。对同种子训练扩展实施精确前缀核验，最后开启原封存布局并保留逐步约束证据。 [任务可行性](../3A-RandomLayout/FINAL_DECISION.md) · [预算扩展](../3C-RandomLayout-Extension/FINAL_DECISION.md) · [独立终测](../3D-Final-Evaluation/FINAL_EVALUATION_REPORT.md)

工作成果集中于复现、阶段化诊断和评价设计，学习和仿真核心实现来自已有仓库。
