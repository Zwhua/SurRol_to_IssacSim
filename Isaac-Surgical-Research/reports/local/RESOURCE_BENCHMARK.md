# 资源实测

| 运行 | 总物理步（含 reset） | GPU 峰值采样 | 最低可用系统内存 |
|---|---:|---:|---:|
| [rl-sprint-01](../../runs/local/rl-sprint-01/resources.csv) | 60721 | 1303 MiB | 887 MiB |
| [rl-extended-01](../../runs/local/rl-extended-01/resources.csv) | 303601 | 1307 MiB | 1305 MiB |

GPU 值为整卡、系统内存为整机，约每 50 个控制步采样两次。实际瞬时峰值与 CUDA 分配器峰值未测到。
CPU PhysX 空场景循环约 4,301 物理步/s，启动约 1.35 s，900 个已记录物理步和 3 次重置通过。

[资源曲线](../../figures/local/resources.png)
