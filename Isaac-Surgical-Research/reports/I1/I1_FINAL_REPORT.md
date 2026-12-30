# I1 运行环境与 PSM 基础仿真验证

**2026 年 11 月 30 日，I1 总体 BLOCKED，不具备进入 I2 的条件。** 本轮取得了主机、网络、USD 和历史保护的真实证据。主机准入与资产闭包分别存在阻塞，需在合规主机继续本阶段。[完整 16 项验收表](STAGE_I1_ACCEPTANCE.md) · [解除条件](BLOCKERS.md)

| 问题 | 本次实测结论与证据 |
|---|---|
| 1–2 执行主机与硬件 | 本地 Ubuntu 24.04.3 WSL2，i9-12900H。RTX 3060 Laptop 实际总显存 6144 MiB、空闲 4345 MiB；WSL RAM 7.6 GiB。低于 I1 准入值，当前无已授权的远端入口。[主机报告](I1_HOST_AUDIT.md) |
| 3 实际安装 | 项目独立 venv 中使用 Python 3.12.3 和 usd-core 25.11。正式 Sim 6.2.0.0、Lab v3.0.0 和 Torch 均未在 I1 环境安装。[实际环境](../../runs/I1/20261130T111128-iCV9gz/environment.json) |
| 4 Vulkan | WSL 的 CUDA API 能识别 1 个设备；Vulkan 实例创建返回 0，物理设备枚举返回 −3、数量 0。[原始输出](../../runs/I1/20261130T111128-iCV9gz/hardware_probe.log) |
| 5–7 Sim、PhysX、Lab | C1、C2、C3 均 NOT_RUN。没有 Kit 初始化、PhysX 求解或 Lab 连接成功的证据。真实入口在主机门停止。[回放](../../runs/I1/20261130T111128-iCV9gz/gate-replay.log) |
| 8 PSM 完整加载 | 固定 ORBIT 提交原文件为 22,248,766 字节，PXR-USDC，SHA-256 和 Git blob 均匹配 I0。OpenUSD 可组合根层，default prim 与 ArticulationRootAPI 均为 /psm，Z-up 且 1 m/单位。工具报告 OmniPBR 和不锈钢 MDL 两项未解析，Kit 完整加载 NOT_RUN。[资产锁](../../runs/I1/20261130T111128-iCV9gz/asset-lock.json) · [解析日志](../../runs/I1/20261130T111128-iCV9gz/usd-static.log) |
| 9 关节与刚体 | 静态读得 13 个关节 prim（7 个转动、1 个移动、5 个固定）和 13 个刚体 prim。8 个可动轴对应 yaw、pitch_end、main_insertion、tool_roll、tool_pitch、tool_yaw、gripper1/2。各 joint/body 完整路径、类型、关联体、USD 限位、驱动与物理属性见两表。PhysX 运行时名称、自由度和质量惯性均待实测。[关节](../../runs/I1/20261130T111128-iCV9gz/usd_static_joint_inventory.csv) · [刚体](../../runs/I1/20261130T111128-iCV9gz/usd_static_rigid_body_inventory.csv) |
| 10–12 步进、复位与异常 | 本次 0 个仿真步、0 次 reset；无数值稳定性、关节漂移、求解器异常或图像结论。已实测的异常为两个 MDL 依赖缺口。官方不锈钢 MDL 与 4 个相对纹理对象可读；模块解析、纹理绑定和渲染仍需 Kit 验证。[二级依赖](../../runs/I1/20261130T111128-iCV9gz/material-dependencies.json) · [纹理内容校验](../../runs/I1/20261130T111128-iCV9gz/material-textures.json) |
| 13 新增工作 | 新增 .gitignore、configs/i1、scripts/i1、tests/i1、reports/I1、runs/I1、独立 .offline-usd 与 third_party 中的 ORBIT 资产和许可证；复用 I0 的原始资产缓存。脚本包含主机准入、独立安装、空场景、Lab PhysX、指纹与依赖检查、单 PSM 实验；5 项纯 Python 测试通过。合规主机首次真实集成仍待验证。[实验入口](../../scripts/i1/run_i1.sh) · [配置](../../configs/i1/psm_smoke.yaml) · [测试输出](../../runs/I1/20261130T111128-iCV9gz/verified-offline-tests.log) |
| 14 历史保护 | Git 工作树前后状态逐字节相同。项目外遍历记录 10,106 个文件条目的路径、长度、纳秒 mtime，排除 Git、私有工具目录、.deps、Python 缓存和本项目；233 项另比 SHA-256，含模型/归一化相关文件、论文 PDF 和验收材料。I0 留存的 8,472 条元数据及 6 个关键内容基线另行复核。19 个 I0 文本输入以统一换行的文本哈希相符。历史策略未经反序列化。[前后校验](../../runs/I1/20261130T111128-iCV9gz/protection-results.json) · [I0 历史范围](../../runs/I1/20261130T111128-iCV9gz/i0-metadata-comparison.json) · [六项内容核对](../../runs/I1/20261130T111128-iCV9gz/i0-key-hashes.log) |
| 15–16 I2 与根因 | I2 门关闭。先取得已授权、符合显存/RAM/RTX Vulkan 条件的原生主机，按固定版本重做准入、安装和 C1–C3，再核实 Kit 材质闭包并执行单 PSM 的 300 步、3 次复位和真实渲染。[阻塞清单](BLOCKERS.md) · [执行协议](EXPERIMENT_PROTOCOL.md) |

本次主记录为 [20261130T111128-iCV9gz](../../runs/I1/20261130T111128-iCV9gz/)，独立启动门回放为 [20261130T111928-seZ41q](../../runs/I1/20261130T111928-seZ41q/)。本次没有训练、策略推理、手术任务迁移或系统配置更改。
