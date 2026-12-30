# Isaac 版本组合

**主线选择 Isaac Sim 6.2.0（Python 分发包 6.2.0.0）＋ Isaac Lab v3.0.0（提交 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4)）＋ Python 3.12。** 该组合针对未来合规 RTX Linux 工作站，已由正式 tag 依赖和 NVIDIA 文档交叉确认。当前 WSL 未通过 RTX/Vulkan 探针且资源不足，I0 没有可声明的本机已运行 Isaac 配置。 [Lab 正式版本](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) · [Lab 固定依赖](https://github.com/isaac-sim/IsaacLab/blob/e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4/pyproject.toml) · [NVIDIA 6.2 跨产品兼容矩阵](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/compatibility.html) · [Sim 6.2 环境安装](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html)

| 用途 | 组合及依据 | 结论 |
|---|---|---|
| C，独立 SurRoL 兼容任务 | Sim 6.2.0，Lab v3.0.0，Python 3.12。固定源码 root `pyproject.toml` 明确限制 Python `>=3.12,<3.13`，pin `isaacsim[all,extscache]==6.2.0.0`。PyTorch/CUDA 按 tag 约束及官方 overrides；使用官方 uv 的 cu130 选择。 | I1 合规远机优先。独立 pin 不跟随默认分支，也不安装全部训练后端。 |
| B，i4h 发布版复现 | 工作流 v0.9.0（`5b430a6d8d8c9cccc547b05b5e079d22b08ade9e`）的 Arena 依赖为 Sim **6.0.1**、Python 3.12、Lab 提交 `ffff603eafc6b74264a5261cc0183d6a65390d78`，另锁 Arena `0a1b8c2`。 | 以发布版自己的依赖隔离执行，不能混入 C 环境。 |
| B，所读 i4h HEAD | `2988beb4cb358affcac3eb48a9fa91b245e71a00` 的 Arena pin Sim 6.2.0.0、Python 3.12、Lab 提交 `39394453ceaac256349ad822e675a93485373667`、Arena `67f5b19`，并应用自有补丁。 | Sim 大版本与 C 一致，Lab 源码和补丁不同。只取工作流参考或独立复验环境。 |
| A，ORBIT-Surgical 历史上游 | `6e47534f7d412e4be523116f250c992a63146883` 的 README 示例软链接 Isaac Sim 4.1.0，Python 源仍导入 `omni.isaac.lab.*`，仓库未给出确定 Lab 锁。 | 仅证实旧 API 世代。整个旧项目的可运行组合还须选对应旧 Lab tag 实测。4.5+ 命名迁移使旧 Python 扩展不能直接装入 C。 |
| C 的已有设备回退 | Lab v2.3.2（`37ddf626871758333d6ed89cf64ad702aef127d0`）矩阵列 Sim 4.5/5.0/5.1。Sim 5.1 用 Python 3.11，4.5 用 Python 3.10。 | 仅用于服务器确有既有环境且供应链／设备兼容性通过时的隔离回退；5.1 官方安装文档已标注不再支持。硬件不足无法靠降版本宣称解决。 |

[ORBIT 源码](https://github.com/orbit-surgical/orbit-surgical/tree/6e47534f7d412e4be523116f250c992a63146883) · [Lab v2.3.2](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/README.md#isaac-sim-version-dependency) · [i4h v0.9.0 依赖](https://github.com/isaac-for-healthcare/i4h-workflows/blob/5b430a6d8d8c9cccc547b05b5e079d22b08ade9e/arena/pyproject.toml) · [i4h HEAD 依赖](https://github.com/isaac-for-healthcare/i4h-workflows/blob/2988beb4cb358affcac3eb48a9fa91b245e71a00/arena/pyproject.toml)

安装方式首选独立 uv 环境，项目仅维护所需 Sim/Lab 数据和锁。开源 Lab 采用 BSD-3-Clause，Isaac Sim 安装包、中间件、流媒体客户端和远程发布资产适用各自条款。I1 记录 CUDA 库／驱动实际版本、pip/uv 解析、提交、资产校验与环境锁；不搬运原 SurRoL 环境。 [Isaac Lab 3.0 安装文档](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html) · [Isaac Sim 许可证](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/licenses-isaac-sim.html)

Isaac Sim 公开仓库的 `v6.2.0` 指向 `74a9356b20250dd60337d90b4b4d913c9454d32b`。已检查 `SimulationApp` 的 headless、空舞台和 renderer 选项及 Compatibility Checker 的 Kit 配置；源码标签内 `VERSION` 的构建标记为 `6.2.0-rc.14`，官方发行包按 6.2.0/6.2.0.0 单独固定。公开仓库代码为 Apache-2.0，Kit、二进制与附带资产仍适用各自的许可条款。 [Sim 固定源码](https://github.com/isaac-sim/IsaacSim/tree/74a9356b20250dd60337d90b4b4d913c9454d32b) · [NVIDIA 发布包](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/download.html)
