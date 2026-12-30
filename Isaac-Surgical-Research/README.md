# Isaac 手术机器人迁移技术预研

I0 于 2026 年 11 月 28 日完成技术预研。建议使用**独立 Isaac Lab 任务工程（方案 C）**，以 ORBIT-Surgical 的既有 PSM USD 进行 I1 环境验收，并将 Isaac for Healthcare 作为手术工作流与后续视觉场景参考。主线锁定 **Isaac Sim 6.2.0 + Isaac Lab v3.0.0 + Python 3.12 + Isaac Sim PhysX**，部署到符合要求的 RTX 原生 Linux 工作站。

当前常规 WSL 能识别 RTX 3060 Laptop（6 GiB）并枚举 CUDA，但 Vulkan 未枚举可用设备；WSL 内存 7.6 GiB，Windows 可见内存约 15.7 GiB。该电脑用于离线开发，I1 主执行机待取得合规远端入口。本轮未安装 Isaac、改动 SurRoL 历史环境、启动迁移或训练。

| 查阅内容 | 文件 |
|---|---|
| 项目边界 | [PROJECT_SCOPE.md](PROJECT_SCOPE.md) |
| 软硬件与版本 | [HARDWARE_ENVIRONMENT_AUDIT.md](HARDWARE_ENVIRONMENT_AUDIT.md) · [ISAAC_VERSION_COMPATIBILITY.md](ISAAC_VERSION_COMPATIBILITY.md) |
| 原始项目与路线 | [RELATED_PROJECTS_COMPARISON.md](RELATED_PROJECTS_COMPARISON.md) |
| SurRoL 资产及模块 | [SURROL_MODULE_AUDIT.md](SURROL_MODULE_AUDIT.md) · [MIGRATION_MAPPING.csv](MIGRATION_MAPPING.csv) |
| 任务一致性／旧策略 | [TASK_EQUIVALENCE_PROTOCOL.md](TASK_EQUIVALENCE_PROTOCOL.md) |
| 首个 PSM 场景验收和后续 | [MIGRATION_ROADMAP.md](MIGRATION_ROADMAP.md) · [RISK_REGISTER.md](RISK_REGISTER.md) |
| 本阶段验收和证据 | [STAGE_I0_ACCEPTANCE.md](STAGE_I0_ACCEPTANCE.md) · [上游源码索引](evidence/upstream_sources.json) |

I1 先验证工作站与既有 PSM 场景。I2 验证运动学和控制。I3 迁移 NeedleReach。I4 迁移两种 NeedlePick 的抓取机制。旧策略、训练及并行从后续阶段开始。
