# 原版资产与 PhysX 属性

入口为 `needle_pick_RL_2.py` 中的 NeedlePickRL。使用普通 `psm.urdf`、`needle_40mm.urdf`、`tray_pad.urdf`。针视觉源 `needle_40mm.obj`，物理采用 `needle_40mm_vhacd.obj` 逐组凸包。EEF 为 `psm_tool_yaw_link`，TIP 为 `psm_tool_tip_link`，双指是 `psm_tool_gripper1_link` 与 `psm_tool_gripper2_link` 的盒碰撞体。

针初始原点 (0.55, 0, 0.6872) m，偏航 18°。初始位置按源类实际使用的 `WORKSPACE_LIMITS1` 和源码偏移换算。源针 marker 在 link 原点本地 X = −20 mm，质心 X = −12.7 mm。运行时针质量 0.3100000024 kg，PhysX 从碰撞体计算惯量，矩阵对角为约 (5.464e−5, 1.131e−5, 6.587e−5) kg·m²。

针与托盘静/动摩擦均为 1.0，双指 0.5，乘积混合。Restitution 0，contact offset 0.5 mm，rest offset 0。夹爪沿用 LP1 之前的加速度驱动和 200 的 maxForce 上限。该驱动、质量缩放及求解器均需独立于 Bullet 标定。固定关节保持碰撞开启，夹爪与针的接触身份按刚体路径过滤。

原始导入的左指 mimic 声明引用缺失，LP1 在场景层移除并向两个指关节独立下达对称目标。三处零质量固定连杆仍由 PhysX 使用小球惯量近似。该配置下已实测实现抓前抬升，近似惯量在其他运动状态下的影响尚待量化。

[运行时物理属性](../../runs/lp1/finger-03/runtime_assets.json) · [修正前日志](../../runs/lp1/finger-02/kit.log) · [修正后日志](../../runs/lp1/finger-03/kit.log)


导入的 PSM articulation 在 USD 上指定 32 次 position solver iteration 与 1 次 velocity iteration。原版 PSM 驱动沿用 LP1 基准的 acceleration 类型，刚度和阻尼分别为 24,000、310（角轴在 USD 单位中换算）。针惯量由凸形状质量属性生成，三处 PSM 固定连杆的小球近似另行记录。

