# 参考项目与迁移路线比较

## ORBIT-Surgical

核对了 README、ICRA 2024 项目论文、固定提交源码中的 PSM／ECM 资产配置、reach／dual reach／lift 的注册与任务配置、Warp 脚本状态机、RSL-RL 训练入口和 robomimic 示范采集。论文报告 dVRK 与 STAR 的 14 个任务及作者的并行训练、合成感知及实机研究；本文 I0 只采用其中的资产与方案作参考。 [ICRA 论文](https://arxiv.org/html/2404.16027v1) · [固定提交](https://github.com/orbit-surgical/orbit-surgical/tree/6e47534f7d412e4be523116f250c992a63146883)

- PSM 配置从随仓库的 `psm_col.usd` 加载，ECM 从 `ecm.usd` 加载。Python 配置有初始关节位置、implicit actuator 和控制参数；针配置使用 `needle_sdf.usd` 并应用自己的资产比例。相同 dVRK 名称不保证几何、自由度顺序和 jaw 零位一致。 [PSM 源码](https://github.com/orbit-surgical/orbit-surgical/blob/6e47534f7d412e4be523116f250c992a63146883/source/extensions/orbit.surgical.assets/orbit/surgical/assets/psm.py) · [ECM 源码](https://github.com/orbit-surgical/orbit-surgical/blob/6e47534f7d412e4be523116f250c992a63146883/source/extensions/orbit.surgical.assets/orbit/surgical/assets/ecm.py)
- 环境注册使用旧 `omni.isaac.lab.envs:ManagerBasedRLEnv`；PSM 配置区分关节控制、绝对 IK、相对 DLS IK。相对 IK 按 tip 和姿态工作，配置 scale=0.5；针提升设置的两指开启目标 ±0.5 rad、闭合 ±0.09 rad，与历史 SurRoL 0/40° 张角定义不同。Reach 用连续姿态跟踪奖励及动作／速度惩罚，默认 1/60 s×2、5 s。Lift 使用接近、抬升高度、目标跟踪及动作率奖励，包含掉落终止，默认 1/200 s×4、2 s。所读路径没有 SurRoL 双指激活及建拆约束协议。 [任务源码目录](https://github.com/orbit-surgical/orbit-surgical/tree/6e47534f7d412e4be523116f250c992a63146883/source/extensions/orbit.surgical.tasks/orbit/surgical/tasks/surgical)
- 针 Warp 状态机含静置、上方接近、下降、闭爪和抬升。数据采集脚本具有遥操作、成功标签、按完成环境刷写 robomimic 数据集的逻辑；RSL-RL、RL-Games、SB3、skrl 的可用配置依任务注册而异，并有 robomimic BC/BCQ 样例。用于比较示范接口与 GPU 并行设计；本轮没有采集或训练。 [脚本控制器](https://github.com/orbit-surgical/orbit-surgical/blob/6e47534f7d412e4be523116f250c992a63146883/source/standalone/environments/state_machine/lift_needle_sm.py) · [示范入口](https://github.com/orbit-surgical/orbit-surgical/blob/6e47534f7d412e4be523116f250c992a63146883/source/standalone/workflows/robomimic/collect_demonstrations.py)
- 仓库代码为 BSD-3-Clause。参考 USD 记录 Git blob 与 SHA-256，转发资产前按项目来源及依赖资产各核对应许可。 [源码许可证](https://github.com/orbit-surgical/orbit-surgical/blob/6e47534f7d412e4be523116f250c992a63146883/LICENCE) · [资产指纹](evidence/orbit_assets.json)

## Isaac for Healthcare Workflows

同时核查公开发布 v0.9.0 和 I0 当日 HEAD。发布版以 Python `Workflow`、TaskGraph/谓词描述动作；HEAD 由 YAML `scene` 和 `rule-based` policy 指向可运行类。两者依赖的 Sim 和 Lab 有差别，见[版本审计](ISAAC_VERSION_COMPATIBILITY.md)。 [发布版工作流源码](https://github.com/isaac-for-healthcare/i4h-workflows/tree/5b430a6d8d8c9cccc547b05b5e079d22b08ade9e/workflows/i4h_workflows/laparoscopic-robotics) · [HEAD 工作流源码](https://github.com/isaac-for-healthcare/i4h-workflows/tree/2988beb4cb358affcac3eb48a9fa91b245e71a00/workflows/laparoscopic-robotics)

| 工作流 | HEAD 场景及控制证据 | 成功及与 SurRoL 的差异 |
|---|---|---|
| `surgical_reach_psm` | 单 dVRK PSM、台面、目标命令；`CartesianReachPolicy` 先保持 TCP，再在根坐标插值到采样目标。 | 位置半径 0.01 m；150 步上限；约 30 Hz。SurRoL 的目标来自初始针 marker 上方、严格 <5 mm、50 步、继续保持。 |
| `surgical_reach_dual_psm` | 两个 PSM 及独立目标，两个 arm action slice 同步；发布版两个 Locate/Hold/MoveToPose 图分支分别声明机器人。 | 两臂各自到 0.01 m 内；150 步上限。适用于后续双臂演示。 |
| `surgical_lift_needle` | dVRK PSM、台面及 SDF 针 USD；`CartesianLiftPolicy` 包含 settle、接近、下降、闭爪、抬升。 | 根坐标针高 >−0.085 m，250 步上限，约 50 Hz。成功条件没有 SurRoL 送达 + 末五步维持。 |
| `surgical_lift_block` | 同 PSM，物体为 peg-transfer block；同类规则控制。 | 根坐标物体高 >−0.075 m，250 步上限。用于检验一般抓取，不参与针布局成绩。 |
| `surgical_lift_needle_organs` | needle_sdf 与器官床，独立场景布置；同类 lift 策略，`position_tolerance=0.07` 用于规则控制器航点。 | 根坐标针高 >−0.085 m，250 步上限。70 mm 是规则控制航点容差；与 SurRoL 中 org 的随机布局命名和严格成功门槛均不同。 |

HEAD 的 `embodiments/psm.py` 包含关节控制、绝对姿态 DLS 与相应二值夹爪映射；注释所说六关节 + jaw 是逻辑关节接口，Cartesian 是 pose 及独立 jaw 输入。场景资产通过 `assets/constants.py` 引用 v0.9.0／`7cf86a1` 医疗资产目录，PSM 为 `Robots/dVRK/PSM/psm.usd`，针、器官和托盘是各自资源。工作流支持 PhysX 默认和 Newton 备选；I0 的对齐定义按 PhysX，后续更换求解器需分开报。 [PSM 实现](https://github.com/isaac-for-healthcare/i4h-workflows/blob/2988beb4cb358affcac3eb48a9fa91b245e71a00/arena/i4h_arena/embodiments/psm.py) · [任务信号](https://github.com/isaac-for-healthcare/i4h-workflows/blob/2988beb4cb358affcac3eb48a9fa91b245e71a00/arena/i4h_arena/envcfg/_surgical.py) · [资产目录配置](https://github.com/isaac-for-healthcare/i4h-workflows/blob/2988beb4cb358affcac3eb48a9fa91b245e71a00/arena/i4h_arena/assets/constants.py)

这五个发布版入口包含规则控制、idle／replay。HEAD 的五个 YAML 均只声明 rule-based 策略。仓库另有 HDF5 动作／状态录制、Mimic 工具及训练入口，通用工作流例程不能作为这五个任务已提供策略权重或 DDPG/HER/DDPGBC 训练的证据。采用 Apache-2.0 仓库代码许可，外置 NVIDIA 医疗 USD、Kit 组件与第三方包各有条款。 [i4h 总体 README](https://github.com/isaac-for-healthcare/i4h-workflows/blob/2988beb4cb358affcac3eb48a9fa91b245e71a00/README.md) · [许可证](https://github.com/isaac-for-healthcare/i4h-workflows/blob/2988beb4cb358affcac3eb48a9fa91b245e71a00/LICENSE)

## 路线选择

| 维度 | A 适配 ORBIT-Surgical | B 适配 i4h | C 独立 Isaac Lab |
|---|---|---|---|
| 版本兼容性 | Python 基于旧 API；更新需迁移命名、配置和后端 | 可按独立发布或 HEAD 的 pin 启动，Lab/Arena/资产紧耦合 | 固定官方 Sim 6.2/Lab v3.0.0 与 Python 3.12 |
| 资产复用 | PSM/ECM/针在仓库；现成 USD 可作对照 | PSM/needle SDF/器官场景和摄像机，依赖外部目录 | I1 用既有 PSM USD；I2 适配实际使用的 SurRoL URDF 与 Mesh |
| 运动学 | 关节、绝对或相对 DLS 控制可参考 | 逻辑双指、TCP、绝对 DLS、双臂示例 | 声明自身 RCM/EEF/TIP、axis/zero 契约，工作量集中 I2 |
| 任务定义一致性 | 训练奖励、动作、姿态与时间差异大 | 规则控制与终止目标不同 | 保留 GoalEnv、尺度、边界、保持窗口及旧 Actor 特征 |
| 接触与抓取 | SDF 样例，需补双指/约束状态机 | SDF/器官参考，原升高判据不同 | 明确实现两套抓取逻辑，报告近似性 |
| 示范接口 | 有 robomimic 采集 | 可参考 HDF5/回放/Mimic | 保留旧数据 schema 并记录 Isaac 新域 |
| 学习 | 若干 PPO 与 IL 胶水 | 通用策略／训练入口；五工作流为规则控制 | 历史 off-policy 自有适配；标准 PPO/IL 供新基线 |
| 并行 | 上游向量化，依赖旧运行环境 | 有向量化 Arena 结构，五场景吞吐待实测 | I8 独立测克隆、接触隔离、吞吐及 VRAM |
| 维护 | 初期易借资源，旧依赖持续成本高 | 可快速演示，版本锁和补丁面更大 | 自己维护任务，一套依赖且便于保留历史契约 |
| 视觉／具身扩展 | 论文、相机与合成数据路径可参考 | 医疗语境、器官与录制资源丰富 | I9 接入相机、合成数据和视觉策略，保持可控比较 |
| 许可证 | BSD-3-Clause 源码及资产来源核对 | Apache-2.0 源码；外部资产单独核对 | BSD-3-Clause Lab + Sim 条款 + 原资产来源 |

**推荐 C 为研究主线，A 提供 I1 的 PSM USD 参考并为 I2 提供关节及接触配置对照，B 保留为独立的手术工作流与传感扩展参考。** 选择依据是任务判据、动作和历史策略输入的可控性，同时减少随参考项目更新的依赖范围。运行时采用已锁定的 Isaac Lab，C 的首个场景本阶段未启动。
