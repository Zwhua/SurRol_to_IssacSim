# 硬件与软件环境审计

检查日期为 2026 年 11 月 27 日。工作站既在实际执行沙箱内探测，也经常规 WSL 环境只读复核，以分开权限隔离和宿主状态。

| 项目 | 本机实测 | 对 I1 的含义 |
|---|---|---|
| 操作系统与架构 | Ubuntu 24.04.3 LTS，Linux 6.6.87.2-microsoft-standard-WSL2，x86_64/amd64；Windows 11 10.0.26200.8655。 | 服务器选原生 Ubuntu 24.04 x86_64。WSL 可继续做离线工作。 |
| CPU | Intel Core i9-12900H；WSL 20 个逻辑 CPU，虚拟拓扑 1×10×2。 | 20 是实际可见逻辑 CPU；客体拓扑不能当作宿主 P/E 核规格。 |
| 内存 | WSL 7.6 GiB，检查时可用约 5.6 GiB，2.0 GiB swap。Windows 可见 16,495,096 KiB，约 15.7 GiB。 | 低于 Isaac Sim 6.2 官方 32 GB 参考下限。 |
| GPU 与驱动 | 常规 WSL `nvidia-smi` 检出 1 张 GeForce RTX 3060 Laptop GPU，6144 MiB，Windows 驱动 621.24，`/dev/dxg` 存在。沙箱内设备不可见且 NVML 初始化失败。 | 真实显存低于 16 GB 参考规格；不能把沙箱结果当成无 GPU，也不能以驱动版本代替渲染验证。 |
| CUDA | WSL 的 CUDA Driver API 可初始化并枚举 1 张卡，报告版本整数 13050。现有 `nvcc` 12.0（12.0.140）。 | 区分驱动 API、系统编译器和新环境 Torch wheel；安装时按固定依赖处理。 |
| Vulkan／图形 | WSL 有 Vulkan loader、多个 Mesa ICD；默认 `vkCreateInstance` 成功，但设备枚举返回 −3、0 个设备。无 `/dev/dri`。WSLg/XWayland 可用，`xrandr` 为 1920×1080；Windows 原生有 Vulkan loader 文件，原生 RTX/Vulkan 枚举未执行。 | CUDA 与 WSLg 已验证，WSL RTX/Vulkan 尚未通过。Headless Kit 仍需实际 Compatibility Checker 与 PSM 场景验证。 |
| Docker | Linux CLI 28.2.2；当前默认 socket 不存在，daemon 无法连接。Windows WSL 列表中 docker-desktop 发行版停止。NVIDIA Container Toolkit CLI 1.18.0 存在。 | 当前无法跑本机容器。未启动 daemon、未改组权限。远端容器还需单独核对 NVIDIA runtime 及设备。 |
| 磁盘 | 当前仓库和 /tmp 在 ext4 WSL 文件系统，可用约 893 GiB（虚拟文件系统视角）。 | WSL 空间足够做文档；宿主 C: 实测可用约 75 GiB，不能依赖 ext4 虚拟容量安排安装。 |
| Python / Conda | base Python 3.13.5，ED4DGS 3.8.20，SurRoL 3.7.16。 | 使用项目独立 Python 3.12/uv。原环境未装包。 |
| 网络 | 沙箱代理端口拒绝连接，直连 DNS 失败。常规会话 GitHub API、raw.githubusercontent.com、PyPI 和 NVIDIA 索引可达，已读取固定提交的源码。i4h 指定 PSM、针与器官三个资产对象 HEAD 均为 HTTP 200。NGC registry 探针返回 401，认证及镜像拉取未实测。 | 索引通达只验证发现阶段；远端的 NGC 镜像拉取、CDN 实际对象、依赖安装和代理链路都需 I1 复核。 |
| Headless / 可视化 | 未启动 Isaac Sim。WSLg 显示通路存在，Vulkan RTX 未通过。Docker Desktop 停止。 | I1 先无显示跑 Compatibility Checker 和源资产场景，记录日志、截图、显存。如需交互，验证原生 Linux GUI、远程桌面或私网 WebRTC。 |

官方 Isaac Sim 6.2 x86_64 表列 RTX 4080、16 GB 显存、32 GB RAM、50 GB SSD，测试驱动为 Linux 595.58.03、Windows 595.97。H100/A100 缺 RT Core，不能用型号算力推定能够跑 Isaac Sim。当前本机不满足 I1 主执行机条件。Windows 原生单场景启动属于低配探索，尚无启动证据。 [NVIDIA 6.2 运行要求](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)

## 远程服务器

工作区、已配置环境和可见 SSH 配置中没有可确认的课题组主机入口。未从历史 known_hosts 推断归属，也未试连任意主机。远程主机的 OS/架构、CPU/RAM、GPU/VRAM、驱动和 CUDA、Vulkan、容器权限、磁盘、Python 和代理、远程显示均未实测。

I1 需要获授权的主机／别名及项目位置。收集 `cat /etc/os-release`、`uname -m`、`lscpu`、`free -h`、`nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv`、`nvcc --version`（有则记）、`vulkaninfo --summary`、`df -hT`、`python3 -V`、`uv --version`、`id`、`docker version` 与 runtime 信息。确认显卡具备 RTX，优先至少 16 GB 显存和 32 GB 内存，视觉或多场景比较使用更大的显存余量。通过私网或受控网络验证远程显示；Headless 日志先于会话连通性。 [NVIDIA 远程部署文档](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/manual_livestream_clients.html)
