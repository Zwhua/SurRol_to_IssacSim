# 本地环境审计

Windows 11 Home 10.0.26200，i9-12900H，14 核 20 线程，物理可见内存 16,495,096 KiB。RTX 3060 Laptop GPU 的 NVML 总显存为 6,144 MiB，驱动为 621.40。复用 F:\W2Isaac\sim，版本构建字符串为 5.1.0-rc.19+release.26219.9c81211b.gl，Kit Python 3.11.13。Isaac Lab 2.3.2 安装目录可见，本地任务使用原生 Kit API 及 CPU PhysX。DDPG 在 WSL 原历史环境中使用 CPU，交互通过 JSON 管道连接 Windows Kit。

独立 Git 分支为 `isaac-local-windows`。I0 的 6.2.0 与 Lab v3.0.0 保持原有验收口径。参考 [本机原始数据](../../runs/local/20261202-win-physics-only-r4/host-start.json)、[GPU](../../runs/local/20261202-win-physics-only-r4/gpu-start.csv) 和 [构建版](../../runs/local/20261202-win-physics-only-r4/isaac-version.txt)。


WSL2 内核为 6.6.87.2-microsoft-standard-WSL2，CPU 学习端使用 Python 3.7.16 和历史依赖目录中的 PyTorch 1.13.1+cpu。工作树产物保存在独立研究目录，分支已创建，产物尚未提交。
