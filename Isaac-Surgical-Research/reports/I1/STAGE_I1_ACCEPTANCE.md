# I1 验收表

**2026-11-30，整体 BLOCKED，I2 尚未开放。** FAIL 表示已执行的检查没有达到条件，NOT_RUN 表示没有相应运行，BLOCKED 表示缺少完成整个验收项的前置条件。

| 编号 | 项目 | 判定 | 证据与观察 |
|---|---|---|---|
| G01 | 主机环境 | BLOCKED | [host.json](../../runs/I1/20261130T111128-iCV9gz/host.json)，WSL2，6144 MiB 显存，7.6 GiB RAM |
| G02 | Vulkan | FAIL | [硬件探针](../../runs/I1/20261130T111128-iCV9gz/hardware_probe.log)，物理设备枚举 −3/0 |
| G03 | 软件版本 | NOT_RUN | [环境记录](ENVIRONMENT_LOCK.md)，正式 Isaac 环境未装 |
| G04 | 环境隔离 | PASS | [实际环境](../../runs/I1/20261130T111128-iCV9gz/environment.json)，OpenUSD 位于本项目独立 venv |
| G05 | Compatibility Checker | NOT_RUN | [启动门记录](../../runs/I1/20261130T111128-iCV9gz/gate-replay.log)，在安装前停止 |
| G06 | Isaac Sim | NOT_RUN | [环境记录](ENVIRONMENT_LOCK.md)，无启动、关闭日志 |
| G07 | PhysX | NOT_RUN | [实验协议 C2](EXPERIMENT_PROTOCOL.md)，无求解器记录 |
| G08 | Isaac Lab | NOT_RUN | [实验协议 C3](EXPERIMENT_PROTOCOL.md)，无 manager/view 运行证据 |
| G09 | PSM 资产 | FAIL | [资产锁](../../runs/I1/20261130T111128-iCV9gz/asset-lock.json)，指纹匹配，静态闭包检查未通过 |
| G10 | Articulation | NOT_RUN | [USD 静态清单](../../runs/I1/20261130T111128-iCV9gz/usd_static_joint_inventory.csv)，无物理 view |
| G11 | 物理步进 | NOT_RUN | [启动门记录](../../runs/I1/20261130T111128-iCV9gz/gate-replay.log)，实际执行 0 步 |
| G12 | 数值稳定 | NOT_RUN | [协议](EXPERIMENT_PROTOCOL.md)，缺少物理状态，发散情况未知 |
| G13 | Reset | NOT_RUN | [协议](EXPERIMENT_PROTOCOL.md)，实际执行 0 次 |
| G14 | 可视化 | NOT_RUN | [协议](EXPERIMENT_PROTOCOL.md)，无真实 PNG、录像或 GUI 会话 |
| G15 | 历史保护 | PASS | [前后校验](../../runs/I1/20261130T111128-iCV9gz/protection-results.json)，元数据、指定内容哈希和 Git 状态一致 |
| G16 | 可复现性 | BLOCKED | [离线测试](../../runs/I1/20261130T111128-iCV9gz/verified-offline-tests.log) 5/5 通过；独立脚本与本次实测记录齐备，完整 Isaac 依赖锁及端到端运行记录待补 |

共 2 PASS、2 FAIL、2 BLOCKED、10 NOT_RUN。C1–C3 和 D1–D4 的运行验收均为 NOT_RUN。
