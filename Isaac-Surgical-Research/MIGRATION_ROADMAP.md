# I1–I10 路线与验收门

| 阶段 | 输入与工作 | 产物与验收门 |
|---|---|---|
| I1 运行环境及已有 PSM 场景 | 合规主机、固定 Sim/Lab 包；先 NVIDIA Compatibility Checker、再 Sim PhysX 空场景、再 ORBIT 既有 PSM USD。单场景，无 RL。 | 主机和版本快照、依赖锁、资产 SHA-256、完整日志及静态校样；加载引用无缺项、Articulation 有预期关节、300 个物理步与 3 次 reset 可完成、状态有限、能退出。 |
| I2 运动学与控制 | 导入当前三任务的 SurRoL 普通 PSM/ECM URDF，比较 ORBIT USD。测试 RCM、EEF、tip、镜头和两指。 | 每关节映射表、固定姿态 FK/IK、符号及饱和测试、RCM 偏差图、夹爪测试。按一致性协议登记工程容差和异常；先完成才进入任务。 |
| I3 NeedleReach | 构建单环境 GoalEnv、marker 和冻结目标，按既定 reset 布局对比历史 Oracle。 | 稀疏奖励边界、2 个有效位姿标尺加各轴动作测试、50 步截断／末五步、终止观测与重复 reset 核对；报告调试子集逐步误差及失败。 |
| I4 固定与 org NeedlePick、抓取物理 | 先固定场景稳定接触，再迁移 org 的随机分布与双指同物规则；逐步追溯两种建／拆逻辑。 | 托盘误触碰、单指、双指、抬升临界值、张爪、掉针、清理及不同对象隔离的正反用例，至少两套复位轨迹库；按历史成功定义报告。 |
| I5 历史策略迁移 | 只读 Actor 与 Normalizer。历史观测上的网络数值对照，历史动作的开环重放，以及同布局冻结闭环。 | 两阶段门槛及模型哈希、配对轨迹和置信区间。先开发、后封存，关闭探索和更新，单独记录域偏移及性能下降。 |
| I6 示范与回放 | 将历史数值示范映射成统一 schema；用已验证的 Oracle 在 Isaac 采集独立示范。 | 检查 episode、布局、动作、成功标签、轨迹与原始接触的关系；数据域与训练／验证／封存划分可追溯。 |
| I7 单环境新策略训练 | 先做既定 off-policy 单批数值校验，再按固定预算运行 DDPG/HER/BC-only/DDPGBC 对照；标准 PPO 可另设组。 | 可审计采样、网络和目标更新，优化数与环境步分开；报告开发／封存成绩。仅 I1–I4 通过才允许启动正式训练。 |
| I8 GPU 并行 | 递增并行环境数，测串行／并行回归、接触过滤、约束 reset、吞吐、显存、故障次数及膨胀开销。 | 单环境和克隆契约一致；相同配置统计 steps/s、P50/P95、显存、物理失败率；在可靠规模冻结并行设置。 |
| I9 视觉与具身研究 | 接入 ECM/外部相机及 RGB/深度，有许可的 i4h 医疗场景作为外部比较。 | 标定和视觉观测数据集、与低维基线相同任务评价、视觉样本泄漏核查。 |
| I10 复现与发布 | 整理协议、模型、数据、风险、许可证，独立复算并在第二台合规主机复验。 | 发布可重建的锁、启动脚本、试验报告、明确许可边界与许可证清单；内部历史材料保持隔离。 |

I1–I4 严格依序。某个门未通过时，继续当前阶段的诊断并保留失败证据；后续训练或并行实验只能在相关验收门通过后启动。

## I1 执行单

1. **确认主机**。取得可访问的课题组主机或合规工作站，运行[环境审计](HARDWARE_ENVIRONMENT_AUDIT.md)中的只读命令。优先原生 Ubuntu 24.04、RTX 4080 级或更高、显存≥16 GB、RAM≥32 GB、SSD≥50 GB；预留资产与实验空间。确认实际 Vulkan 物理设备为 NVIDIA RTX，记录 Linux 实际驱动并与官方支持矩阵核对。若计划使用 Docker，核验 daemon、当前用户权限、NVIDIA runtime 和小型容器 GPU 枚举。
2. **冻结软件**。将 Isaac Lab checkout 固定为 `v3.0.0` 并核验提交 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`。使用独立 Python 3.12 与 uv 环境，按 tag 的 Isaac Sim 6.2.0.0、官方 overrides 和 Torch CUDA wheel 安装；或将官方 Linux 6.2 容器固定到镜像摘要。记录 `python -V`、`uv pip freeze`、驱动、实际 backend 与资产路径。只在新项目路径安装，按正式 6.2 指南逐项执行。 [Lab 固定安装章节](https://github.com/isaac-sim/IsaacLab/blob/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4/docs/source/isaaclab/installation.rst) · [Sim 安装说明](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html)
3. **执行 Compatibility Checker**。使用 6.2 的包或容器提供的 Compatibility Checker，保存 GPU、VRAM、完整 stdout/stderr 和退出码。Python 包入口为 `isaacsim isaacsim.exp.compatibility_check --no-window`，二进制／容器入口为 `./isaac-sim.compatibility_check.sh --/app/quitAfter=10 --no-window`。随后运行单进程、无窗口、明确选择 Isaac Sim PhysX 的空场景，在有限物理步后主动退出。Lab v3 默认路径可能使用 Newton；只导入 `isaaclab`、跑默认空场景或看到 CUDA 张量均不足以通过。直接用 Sim 的 `SimulationApp` 加载 PhysX 可以单独证明 Kit 启动，之后再验证 Lab 连接该后端。
4. **加载已有单臂 PSM**。按[资产指纹](evidence/orbit_assets.json)下载 ORBIT 的 `psm_col.usd` 到新项目的独立依赖目录，核对字节数、SHA-256 和原始提交。先作为 USD 引用加载在空场景，检查默认 prim、USD layers／references 与材料依赖、Articulation Root 和刚体／关节数量。建立平面、灯光和相机；按 ORBIT 固定源码记录其初值和执行器参数。I1 验收只读 Articulation 状态并跑 300 个物理步、3 次复位；连续控制与 RCM/动作测试属于 I2。可在单独隔离的 i4h 环境用 `surgical_reach_psm` 做额外演示，主线验收以 PSM USD 的单场景为准。 [ORBIT PSM 配置](https://github.com/orbit-surgical/orbit-surgical/blob/6e47534f7d412e4be523116f250c992a63146883/source/extensions/orbit.surgical.assets/orbit/surgical/assets/psm.py)
5. **留存可复核结果**。保存 `host.json`、版本和依赖锁、`asset-lock.json`、`compatibility.log`、`kit-empty.log`、`psm-smoke.log`、关节和 reset 摘要、1 张单场景图或远程会话截帧。检查 PhysX backend、资产引用、300 步有效、3 次 reset 位姿正常、无非有限状态、进程正常关闭。资产加载错误、CPU 回退或引用缺失时记录失败与选择依据。交互可视化如无法接入则注明；Headless 成功仍须有独立日志和指定相机图。

I1 启动的具体阻塞条件是尚无可访问的合规主机入口。当前笔记本继续承担源码、资产结构和离线设计工作。
