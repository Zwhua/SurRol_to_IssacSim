# 单环境下，Isaac 的步进吞吐量较低

到达每秒约 34.2 对 22.8 步，随机抓取约 50.3 对 13.9 步，前者为 PyBullet。

机器搭载 i9-12900H、RTX 3060 Laptop 6 GiB，Windows 11 可见内存约 15.7 GiB。源端为 Ubuntu WSL、PyBullet 3.0.9，目标为 Windows 原生 Isaac Sim 5.1.0，CPU PhysX，GPU dynamics 关闭。两端无在线相机采集。每秒控制步以累计 50 步调用耗时计算，物理步率为该值乘 48。
计时不含重置和策略推理。随机任务源端平均推理 0.18 ms，目标端 0.12 ms。源端记录进程最大 RSS，目标端记录重置后的 Kit 工作集。显存为整机采样，目标端训练还包含 WSL 通信。部分任务同时运行，这些数字描述本次执行，不能外推到隔离机器或 GPU 并行模式。

证据见 reproducibility/system.txt，evaluation_results/groups.csv，training_logs/I*/resources.csv
