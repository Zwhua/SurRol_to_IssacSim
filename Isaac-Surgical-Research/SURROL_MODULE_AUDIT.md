# SurRoL 模块审计

核心实验使用 [SurRoL_code/Benchmark/state_based](../毕业设计/SurRoL_code/Benchmark/state_based)，以阶段协议和实际 import 为准。两种 PSM 环境基类都导入 `surrol.robots.psm`。因此三个目标任务实际使用普通 `psm.urdf` 和普通 `needle_40mm.urdf`，不能由任务名里的 RL 后缀推断资产。Reach 和 org 实例化 ECM；固定抓取任务入口无独立 ECM。其他 PSM、ECM 和针变体列入资产审计，暂不纳入首批任务。

## 资产与物理表示

| 对象 | 本地证据与核查结果 | 迁移处理 |
|---|---|---|
| PSM | `surrol/assets/psm/psm.urdf` 共 17 links/16 joints，14 条视觉 Mesh 引用及 2 条碰撞 Mesh 引用，另含几何基元。关节名保留 yaw、pitch_end、main_insertion、tool_roll、tool_pitch、tool_yaw、左右 jaw 及随动关节；部分有 mimic。实际 EEF、tip、RCM 和两指分别是 PyBullet 5、8、13、6/7。 | I1 用参考 USD 验证 Isaac 运行。I2 在新目录导入 URDF 作正式候选，记录 `关节 → 刚体 → prim`；若合并固定关节，保留 EEF/TIP/RCM frame 或以显式刚体偏移替代。 |
| ECM | `ecm/ecm.urdf` 共 12 links/11 joints，9 条视觉和 3 条碰撞 Mesh 引用。代码 4 自由度 R/R/P/R，EEF 4、相机 tip 5、RCM 10；记录 eye/target/up 和投影约定。 | 保留几何和相机外参做适配；学习观测无图像。同步相机姿态、光轴和渲染只在视觉里程碑验证。 |
| 原始资产变体 | `psm_ori.urdf` 是 WPI-AIM 资产原始导出，26 条 `package://dvrk_description/...` 引用无法由当前本地相对路径解析。当前三任务的直接 Mesh 路径均存在。PSM/ECM README 追溯到 WPI-AIM dVRK 与 AMBF Mesh，修改版重排为可做 IK 的串联拓扑。 | 保留来源与版本，优先使用实际生效修改版；资产再分发逐项核对上游条款。 |
| 针 | `needle/needle_40mm.urdf` 含根刚体及六个固定标记。视觉以 `needle_40mm.obj`，碰撞在 URDF 单独定义。任务标记为 link 1 即 `waypoint_1`，相对主链原点 X = −0.02 m。根惯性原点在 X = −0.0127 m，URDF 部分惯量为零，导入器及引擎可能重建惯量。 | 视觉 Mesh 与接触几何分开；显式保存 marker、link 原点和质心，核对质量、惯量和接触材质实值。比较凸分解、SDF 或多段凸近似的实际接触，避免单凸包填平针的弯曲开口。 |
| 托盘与台面 | `tray/tray_pad.urdf` 共 6 links/5 fixed joints，2 个可视 Mesh，碰撞由基元定义，四边及垫层独立。三目标任务均用托盘位置 (0.55,0,0.6751) 未缩放，台面另由 PSM 基类加载。 | 可移植几何和相对布局，导入后对齐底面、边缘、垫层厚度及碰撞过滤。确认托盘静态，针动态；目标可视化 prim 不应成为抓取对象。 |

四份资产清单由 XML 只读解析生成，共 13 个 URDF、150 个几何条目、110 个关节条目、121 个惯性条目。Mesh 路径检查按原文件相对路径进行。文件存在只能证明路径可解析，USD 转换、比例、惯量、动力学仍需 I1/I2 验证。[URDF](evidence/asset_urdf.csv) · [几何](evidence/asset_geometries.csv) · [关节](evidence/asset_joints.csv) · [惯性](evidence/asset_inertia.csv)

## 机器人与任务逻辑

| 模块 | 源码定位及观察 | 处置 |
|---|---|---|
| PSM / ECM 运动学 | `surrol/robots/arm.py:89–113,145–216,217–299` 读取 Bullet FK，以 RCM/world 刚体变换表达控制；逆解用 `calculateInverseKinematics`，再按运行时限位和主动关节提取，平移关节随 SCALING。类的 MDH 和 Jacobian 用于分析。PSM 六自由度、ECM 四自由度。 | 保留坐标、关节和 MDH 校验数据；PyBullet 求解调用改为 Isaac Articulation + DLS／外部显式 IK；用 I2 网格对齐 FK、RCM 和末端轨迹。 |
| PSM 夹爪及并联件 | `robots/psm.py:70–119` 读数 −q6+q7，两指目标为 ±半张角，夹爪电机 position control force=2，分配随动 pitch；`_set_constraint` 存在实验性 gear/P2P 定义，实际 `Arm.__init__:59–81` 只调用 `_set_collision`，约束调用被注释；历史夹爪及支链通过目标关节计算工作。 | 双指目标、限位、联动独立验证；审查 USD importer mimic 与手动驱动冲突；以活跃路径为证据配置。 |
| 控制命令 | `psm_env_RL.py:188–226`、`psm_env.py:194–231`，世界 XYZ 增量、绝对 roll/pitch 基准和相对 yaw，位置窗口夹限。Reach 覆盖 yaw 并锁夹爪；固定 ±30°、org ±20° 每步。夹爪输入严格 <0 为闭、≥0 为张，实际目标张角 0°/40°。 | 动作语义直接复用成协议，实现 Isaac 控制适配。独立测试符号、限位、夹爪零点及 EEF/tip 偏移。 |
| Reach | `needle_reach_RL.py:24–110`；注册 `NeedleReachRL-v0`。7 维状态，实际目标为 PSM tip，期望目标为初始针标记上方 5 mm；针存在但 `has_object=False`。 | 重建布局、目标及锁定动作分量。目标按稳定后的原始布局取值；随后针移动不重新采样目标。 |
| 固定 NeedlePick | `needle_pick_RL_2.py:14–144`；注册 `NeedlePickRL-v0`。针居中、yaw 0.1π、目标 XYZ 固定，回合是同一实际场景。 | 重建固定布局和抓取状态机；计划先做固定场景，再做 org。 |
| org NeedlePick | `needle_pick_org.py:19–175`，`3D-Final-Evaluation/org_adapter.py` 注册 `NeedlePickOrg3B-v0`。针 XY、yaw 和目标 XY 按原生成式变化；普通针和 PSM，支持 ECM。类标志 `haptic=True`，实际 `_contact_approx=False`。 | 复现三类实际坐标源及接触状态机；haptic 在此入口使抬升前置门不生效，约束仍须双指同物。 |
| 接触及约束 | `psm_env_RL.py:246–354`、`psm_env.py:250–390`。闭爪操作以双指接触激活，控制步推进后回调建约束。固定环境先激活，再等标记抬升 >5 mm；已捕获时至少一指接触。org 建立及维持都检查双指对同一刚体。两者张爪或不再符合维持条件解除，连接 EEF 与针根，Bullet `maxForce=20`。 | 重实现按指尖和针刚体过滤的报告、关联身份、建／拆约束、reset 清理和失败日志；保留行为门槛，求解力参数单独标定。 |
| Oracle | Reach 采用误差、历史死区及按最大分量缩放；Pick 四航点接近、下降、闭爪、运送，针方向允许 π 等价选择，严格推进阈值 0.1 mm、0.01 rad（按源码归一化表达）。 | 几何规则保留；移植为独立策略函数，yaw 误差算法按旧代码逐步匹配。等价基线避免使用 i4h 或 ORBIT 的不同阈值。 |
| Gym／评价 | `surrol/gym/surrol_env.py:88–151`，GoalEnv 字典及旧 4 返回值；[逐步仪表](../毕业设计/2-NeedlePick/instrument.py) 含触指、约束 ID、抬升和末五步；[org 评价](../毕业设计/3D-Final-Evaluation/org_adapter.py) 增加曾抓取及曾抬升条件。 | 仿真向量接口、自动复位和 terminal observation 适配；保留奖励及逐步指标的可复算函数。 |

## 学习与旧工件

| 对象 | 层级及迁移动作 |
|---|---|
| DDPG | `rl/agents/ddpg.py:74–149`。网络权重与计算逻辑可用作数值参考；回放、设备、批形状和设备转换需适配。保留 Critic 无 done 掩码、目标裁剪、动作正则、软更新及探索开关，旧策略推理不依赖 Critic。 |
| HER | `rl/modules/replay_buffer.py:85–121`。future k=4，采同回合未来达成目标，使用 `ag_next` 复算同一稀疏奖励；向量化时按 env ID 与 episode ID 隔离，禁止跨 reset。 |
| BC-only | `rl/agents/bc.py`、`2C-NeedlePick-Demo/train_demo.py:38–89`。示范池沿用 HER，重标只改变目标条件，保留动作，奖励不进监督损失。推理、训练时归一化路径按旧分支区分。 |
| DDPGBC | `rl/agents/ddpgbc.py:20–72`。混合池 Critic→Actor，示范池 Critic→Actor，再软更新。目标 Critic 的 Q-filter 用 ≥，权重 5。既有 RSL-RL 等 PPO 入口可用于后续新基线，历史算法复现需自有 off-policy 采样适配。 |
| Actor 与 Normalizer | [到达选模清单](../毕业设计/1B-Final/evaluation/selection.json)、[固定正式模型](../毕业设计/2-Final/evaluation/test_plan.json)、[固定历史权重与统计](../毕业设计/2D-Checkpoint/evaluation/historical_weights_and_norms.json)、[多布局冻结清单](../毕业设计/3D-Final-Evaluation/MODEL_FREEZE_MANIFEST.json)。冻结文件与观测／目标归一化成对读取；10/22 维 Actor 输入，5 维动作，三层 256 ReLU 和 tanh。迁移前仅保留为参考，I5 单独做数值与行为对照。 |
| 示范 | 固定 30 条、1500 转移，一条独特轨迹；org 30 条不同布局、1500 转移。有可审查数值 NPZ、历史仓库格式 NPZ 和逐步 JSON。旧示范可用于原始回放、映射和学习基线，须标注 PyBullet 域，与 Isaac 新示范分开。 [固定清单](../毕业设计/2C-NeedlePick-Demo/demonstrations/manifest.json) · [多布局清单](../毕业设计/3B-RandomLayout-DDPGBC/demonstrations/manifest.json) |
| 阶段物理指标 | 近距 ≤8 mm；参考对准 ≤4 mm 且经 π 等价折返偏航 ≤15°；闭爪双指接触；约束；针标记相对 reset 抬升 >5 mm；目标严格 <5 mm；完整成功按协议。阶段是各事件统计。 | 直接复用定义和汇总；物理来源换 Isaac 的接触与关节约束诊断，建立逐回合 trace schema。 |

[逐项迁移清单 CSV](MIGRATION_MAPPING.csv) · [跨平台协议](TASK_EQUIVALENCE_PROTOCOL.md)
