# 迁移实现

以 renderer-free Kit 体验运行 CPU PhysX，240 Hz、48 子步、50 步时限和单环境。以源 URDF 机械臂、托盘碰撞件和针的原始 VHACD 几何构建场景。实际关节控制使用 PhysX 雅可比矩阵与关节位置目标。通过 Gymnasium 接口将真实状态交给 WSL 历史 DDPG、HER、Normalizer 和优化器。

从 Windows PowerShell 将 [启动脚本](../../scripts/local/run_reach.ps1) 复制到 Windows 本地临时目录后，以 `-Project` 指定研究目录 UNC 路径。依次用 `-Mode source_control`、`contract`、`oracle`、`sprint` 执行，每次使用唯一 `-Name`。用 `-Mode evaluate -Checkpoint runs/local/<训练名称>/step_001000.pt` 启动独立策略推理。该脚本使用既有导入产物和既有运行时。物理参数与范围见 [本地配置](../../configs/local/low_resource.yaml)。


## 交付影像

帧内容由实测 Isaac 状态绘制，采用离线轨迹视图。

- [PSM 实测位姿图](../../videos/local/psm_recorded_pose.png) · [PSM 运动视频](../../videos/local/psm_recorded_joint_motion.mp4)
- [Oracle 视频](../../videos/local/needle_reach_oracle.mp4)
- [1,000 步 Actor 失败回合](../../videos/local/actor_1000.mp4) · [5,000 步 Actor 成功回合](../../videos/local/actor_5000.mp4)

