# I1-A 主机准入审计

2026-11-30 在当前工作区分别从隔离沙箱与常规 WSL 执行同一只读探针。主机结论为 **BLOCKED**。当前会话没有提供已授权的服务器端点，可见 SSH 用户配置没有主机别名。服务器、集群和原生 Windows 渲染均未测试。

| 项目 | 常规 WSL 实测 | 准入判断 |
|---|---|---|
| OS、CPU | Ubuntu 24.04.3 LTS；6.6.87.2-microsoft-standard-WSL2；x86_64；i9-12900H，20 个可见逻辑 CPU | 当前是本地 WSL2 |
| 内存和磁盘 | 7.6 GiB RAM，5.5 GiB 可用；项目所在文件系统可用 957860487168 字节，Windows 映射 C 盘约 74 GiB 可用 | RAM 低于 32 GB；WSL 虚拟磁盘数字不能作为宿主安装预算 |
| RTX | 1 张 NVIDIA GeForce RTX 3060 Laptop，6144 MiB 总显存，查询时空闲 4345 MiB；设备通道为 /dev/dxg | RTX 型号可见，显存低于 16 GB |
| 驱动及 CUDA | KMD 621.24，NVML 工具 620.73.02；cuInit 成功，设备数 1，Driver API 13050；nvcc 12.0.140 | Windows 驱动版本高于官方测试例 595.97。WSL 的 Linux Kit 驱动资格仍未成立；新环境 Torch wheel 未安装 |
| Vulkan | 缺少 vulkaninfo；直接调用 loader，vkCreateInstance 为 0，vkEnumeratePhysicalDevices 为 −3，枚举 0 个设备 | G02 FAIL。沙箱另有 NVML 隔离，常规 WSL 复核得到相同 Vulkan 结果 |
| Python | 系统 /usr/bin/python3 为 3.12.3，PATH 首选 Python 为 3.13.5，glibc 2.39，uv 0.9.11 | 独立解析环境复用了系统解释器创建 venv。GLIBC 高于轮子要求 2.35 |
| 容器、图形 | Docker CLI 28.2.2，NVIDIA Container Toolkit CLI 1.18.0；无 daemon socket；未执行容器设备映射、GUI 或 headless 渲染 | 容器和 GUI 均没有运行凭据 |

6.2 官方参考最低配置为 RTX 4080、16 GB 显存、32 GB RAM、50 GB SSD；Linux 测试驱动 595.58.03。项目执行前还要检查实际空闲资源和同卡 Vulkan 枚举。[官方规格](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)

默认网络路径中 GitHub API 返回 HTTP 403，其余五个探针 TLS 超时。常规 WSL 直连重试时，GitHub tag、PyPI、NVIDIA 索引、Torch cu130、固定 ORBIT USD、NVIDIA Simple Room 六个端点均返回 HTTP 200。索引可读，整套 Isaac 环境尚未下载验证。四个真实材质纹理另有 GET 和内容校验。

[结构化结果](../../runs/I1/20261130T111128-iCV9gz/host.json) · [完整主机探针及退出码](../../runs/I1/20261130T111128-iCV9gz/hardware_probe.log) · [沙箱结果](../../runs/I1/20261130T111128-iCV9gz/sandbox/host.json) · [默认网络](../../runs/I1/20261130T111128-iCV9gz/network_probe.log) · [直连网络](../../runs/I1/20261130T111128-iCV9gz/direct/network_probe.log)
