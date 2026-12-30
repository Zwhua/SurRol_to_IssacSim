# LP3 资源与运行环境

Windows Isaac Sim 5.1 原生 CPU PhysX，renderer-free。单 Kit 串行运行。Actor/Critic 的更新在 WSL 的 CPU PyTorch 学习进程中运行，在线日志通过 JSON 桥流式写入。启动门取三个样本，每个至少 2048 MiB。回合边界低于 1536 MiB 记警告，连续两次低于 1024 MiB 安全退出。

| 运行 | 启动采样 MiB | 边界最低 MiB | 告警次数 | 状态 |
| --- | --- | --- | --- | --- |
| t0-repeat | 1511, 1821, 1815 | — | 0 | 未完成 |
| t0-repeat-r2 | 2106, 2110, 2120 | 1230 | 19 | 完整 |
| t2-reproduction | 2102, 2099, 2050 | 1172 | 5 | 完整 |
| paired | 2287, 2293, 2346 | 1182 | 33 | 完整 |
| t0-development | 1785, 1767, 1766 | — | 0 | 未完成 |
| paired-clean | 2128, 2088, 2076 | 1486 | 13 | 完整 |
| checkpoint-eval | 2406, 2408, 2443 | — | 0 | 完整 |
| eval-t2-2 |  | 1772 | 0 | 完整 |
| eval-t2-10 |  | 1831 | 0 | 完整 |
| eval-t2-20 |  | 1740 | 0 | 完整 |
| eval-t2-50 |  | 1447 | 3 | 完整 |
| eval-t2-100 |  | 1419 | 3 | 完整 |
| eval-u1-50 |  | 1344 | 3 | 完整 |
| eval-u2-50 |  | 1294 | 3 | 完整 |
| eval-u3-50 |  | 1369 | 3 | 完整 |

首次 T0 复跑被启动门拦截。真实 T0 复跑与原版 DDPGBC 短跑使用通过启动门的后续尝试。

[Isaac build](../../runs/lp3/isaac-build.txt)、[离线启动采样](../../runs/lp3/offline-preflight.json)、[在线 learner RSS](../../runs/lp3/t2-reproduction/learner-memory.jsonl)、[内存曲线](../../figures/lp3/10_resources.png)
