# 抓取任务入口、控制与物理条件

| 项目 | 随机 RL 变体 | 固定 RL 任务 | 仓库保留的随机任务 |
|---|---|---|---|
| 任务类 | needle_pick_RL.NeedlePickRL | needle_pick_RL_2.NeedlePickRL | needle_pick_org.NeedlePick |
| 调用 | 本轮进程内 Gym 别名，50 步 | NeedlePickRL-v0，50 步 | 本轮进程内 Gym 别名，50 步 |
| 基类／器械 | psm_env_RL_2、psm_RL.urdf | psm_env_RL、psm.urdf | psm_env、psm.urdf |
| 针与相机 | needle_40mm_RL.urdf，带 ECM | needle_40mm.urdf，无附加 ECM | needle_40mm.urdf，带 ECM |
| 针 XY／偏航 | 中心各轴均匀 ±10 mm，偏航均匀 ±π/2 | 中心，0.1π | 同左侧随机分布 |
| 目标 | XY 独立高斯，标准差 10 mm，Z 固定 | XY 固定，Z 固定 | 同左侧随机分布 |
| 首次张爪下降的高度 | 针标记上方 6.5 mm | 上方 9.5 mm | 上方 9.5 mm |
| 建立固定约束 | 双指激活，建立时复核双指同物，无抬升门槛 | 双指激活后，针标记高于初始化 5 mm | 双指激活，建立时复核双指同物，haptic=True 使高度条件直接通过 |
| 保持／解除 | 双指持续接触同一刚体，张爪或失去该条件则解除 | 至少一指接触针，张爪或两指均失去接触则解除 | 同左侧随机变体 |

随机 RL 针与普通针 URDF 的基体质量声明分别为 0.01 与 0.31。两种随机任务同时存在器械、针及抓取高度差异，因此跨任务对照无法把结果唯一归因于其中一项。

三种任务均在托盘上初始化针，PSM 从工作区 X 下界、Y 上界、Z 中点开始。初始器械方向四元数为 (0.5, 0.5, −0.5, −0.5)。计算采用世界坐标，三个任务均使用 SCALING=5。观测和航点的位置差乘 200 转为 mm。生效的工作区由基类 WORKSPACE_LIMITS1 加末端偏置后缩放，目标高度为工作区上界下方 40 mm。仿真每控制步 0.2 s，Gym 在第 50 步截断。原生成功为针标记距目标严格小于 5 mm，成功奖励 0，其余 −1。

四个航点按源码从 0 编号。WP0 张爪接近针标记上方 14.5 mm。WP1 继续张爪下降，WP2 在同一位姿闭爪。WP3 闭爪移动到目标上方 10.2 mm。Oracle 在针标记的偏航与反向偏航中选取到当前器械偏航的较短路径，比较时用 wrap_angle。实际控制时使用目标减观测偏航的直接差，裁剪到 ±0.4，单位为弧度。平移差先除以 0.01×SCALING，必要时按最大绝对分量归一化，再乘 0.4。推进需要平移门槛与偏航门槛同时满足，分别对应小误差区内距离严格小于 0.1 mm 和偏航差严格小于 0.01 rad。达标当步仍输出当前航点动作，下一次调用才读取后续航点。接口把动作裁剪至 ±1，XYZ 乘 0.01×SCALING，偏航动作乘 20° 后更新世界姿态；负夹爪动作触发闭合。四个航点结束后 Oracle 保持闭爪。

注册的标准 NeedlePick-v0 指向 needle_pick:NeedlePick，当前模块实际定义 NeedlePickFullDof。其基类 psm_env_full 在导入时需要 dvrk、rospy、PyKDL，2D 实测首先因缺少 dvrk 退出。即使解决依赖，类名仍需核对，该文件的四航点与推进循环均注释，现有 Oracle 返回七维静态动作。另一个注册的 NeedlePickDataRL-v0 使用固定针与固定目标。两条入口均不能直接替代此次随机脚本验证。

上游 SR-VPPV 提交 10f7c8f 的 Git blob 对比显示，四个任务文件、两个 RL 基类、Gym 注册表及两种 PSM 类均与本地相符。成功入口的 psm_env.py 有一项既存适配，将 MPM 软体模块的导入推迟到软体初始化时。差异不涉及刚体抓取控制。2D 及本轮的临时别名、独立回合初始化、物理指标和日志属于本地实验代码。此前 2D 可行性报告曾把固定与随机任务写成相同基类，本表按实际 import 纠正。 [文件哈希](evaluation/source_provenance.json) · [基类差异](logs/psm_env_upstream.diff) · [上游提交](https://github.com/med-air/SurRoL/tree/10f7c8fbb8f6585cb41e09a2ff9231b126266765/Benchmark/state_based/surrol)
