# 资源审计

离线 BC 阶段无 Kit。Windows 与 WSL 空闲/CPU PyTorch/示范阶段分别记录。在线记录 Kit 单独、Kit 与学习端共存、Demo/Online 分配和第一次 DDPGBC 更新后的采样。测得 Windows 数值为整机可用内存，WSL 进程记录 RSS 与匿名内存。

| 运行 | Kit 单进程时可用 MiB | 同时运行最低 MiB | 物理步 |
|---|---:|---:|---:|
| ddpgbc-scratch-01 | 4290 | 3699 | 64580 |
| ddpgbc-t2-01 | 3787 | 3062 | 16145 |

[空闲](../../runs/lp2/host-initial.json) · [WSL 逐阶段](../../runs/lp2/wsl-offline-memory.jsonl)

进程检查和换页遥测见 [Kit 私有内存与工作集](../../runs/lp2/kit-process-sample.json)、[分页采样](../../runs/lp2/host-paging-snapshot.json) 与 [结束后进程和内存](../../runs/lp2/host-after.json)。在线池和示范池容量有限，数据按回合保存。完整优化器和随机状态恢复尚未验收。
