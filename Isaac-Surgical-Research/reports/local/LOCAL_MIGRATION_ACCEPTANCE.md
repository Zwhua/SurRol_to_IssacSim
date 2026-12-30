# Windows 本地探索验收

| 项目 | 状态 | 结果 |
|---|---|---|
| L0 环境审计 | PASS | 实测 Windows、WSL、GPU、系统内存及复用的 Isaac Sim 环境。 |
| L1 基础 Isaac | PASS | Windows CPU PhysX 完成 900 个记录步、3 次重置并正常退出。 |
| L2 PSM 控制 | PASS | 原版 PSM 关节限位、XYZ、EEF、TIP、RCM 及夹爪张合通过。参考资产完成双向关节测试。 |
| L3 NeedleReach | PASS | 本地任务契约通过，Random 0/10，Oracle 10/10。逐步跨引擎等效仍待独立量化。 |
| L4 RL 接入 | PASS | 真实 Isaac 交互、同回合 HER、原版 Actor/Critic 与目标网络更新通过。 |
| L5-A 1,000 步 | PASS | 400 次优化更新，检查点独立重载并交互。 |
| L5-B 5,000 步 | PASS | 3,600 次优化更新，独立评价 Final 10/10，Hold5 10/10。 |
| L5-C 20,000 步 | NOT_RUN | 本轮在 5,000 步结束。按实测速率，现有入口从头复跑到 20,000 步约需 24.5 分钟。 |
| L6 历史策略 | PASS | 冻结模型 CPU 数值对照通过，独立 Isaac Final 9/10，Hold5 9/10。 |
| L7 NeedlePick | NOT_RUN | Reach 的闭环已具备，双指接触、约束和 reset 验证待运行。 |
| 场景影像 | PARTIAL | 已交付真实 Isaac 轨迹生成的离线可视化和 480×360、10 fps 视频。原生 Kit 截图和场景渲染视频受图形后端问题阻塞。 |
| SAFE 历史保护 | PASS | 历史目录文件清单、大小、mtime 与所选 SHA-256 对照一致。 |

单种子结果显示了本地开发集上的学习趋势。正式硬件准入沿用 [I0 验收](../../STAGE_I0_ACCEPTANCE.md)。

[训练与策略评估](TRAINING_RESULTS.md) · [资源实测](RESOURCE_BENCHMARK.md) · [PSM 控制](PSM_CONTROL_VALIDATION.md) · [执行限制](BLOCKERS.md)

