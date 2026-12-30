# 资源实测

Oracle 与随机合计 2,000 环境步和 129,160 物理步，153.66 秒，约 13.02 steps/s。单环境，Windows CPU PhysX。

| 运行 | 物理步 | 显存整卡采样峰值 MiB | 最低可用内存 MiB |
|---|---:|---:|---:|
| [pick-her-sprint-01](../../runs/lp1/pick-her-sprint-01/resources.csv) | 64580 | 3707 | 225 |

资源日志记录采样值。原生渲染为有单独超时的探针，训练使用 renderer-free Kit。
训练短跑在 950 步采样到约 225 MiB 可用物理内存，最后一段执行明显变慢。DDPG/HER 独立评价末次约 996 MiB 可用内存。本轮因此保持短跑预算，随后 DDPGBC 资源门连续三次低于 1 GiB，未启动下一训练进程。GPU 采样是整卡总用量，包含同期其他负载。

[DDPG/HER 资源曲线原始采样](../../runs/lp1/pick-her-sprint-01/resources.csv) · [WSL 进程资源](../../runs/lp1/pick-her-sprint-01/wsl-process.json) · [启动前保护门](../../runs/lp1/ddpgbc-memory-gate.json)
