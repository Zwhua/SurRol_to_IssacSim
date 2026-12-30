# LP3 复核入口

Windows 使用本机 Isaac Sim 5.1 的 `F:\W2Isaac\sim` 安装。原生作业通过 `scripts/lp3/run_lp3.ps1` 检查三次主机可用内存并禁止并行 Kit。脚本参数 `Project` 指向 `Isaac-Surgical-Research` 的 Windows 可访问路径。以新目录名运行，保留已有日志。

| 任务 | 原生运行参数 |
|---|---|
| T0 固定布局复验 | `-Mode T0 -Actor <project>/runs/lp1/frozen-policies/ddpgbc_72411.npz -Count 20` |
| 原版 T2 复现 | `-Mode t2 -Train -Actor <WSL repository>/2-Final/checkpoints/seed_72411/step_020000.pt -Count 250 -Cycles 10` |
| 独立单步动作配对 | `-Mode paired` |
| 原固定布局阶段补采 | `-Mode paired-clean` |
| 独立 T0 开发扰动采集 | `-Mode development` |
| T2 和 U 检查点闭环 | `-Mode checkpoints` |

离线训练使用 WSL SurRoL Python 环境，CPU 两线程。先确认启动门，运行 `scripts/lp3/dataset.py`、`calibrate.py` 和 `decomposition.py`。已有检查点可以直接用 `archive_audit.py` 核对张量、复算配对排序并生成 T2 独立推理文件。该脚本以 NumPy 复算验证集 Q 与 PyTorch 日志并检查一致性。

`scripts/lp3/audit.py` 汇总真实原始回合，`reports.py` 生成验收与实验说明，`figures.py` 和 `replay_video.py` 从记录生成静态图和轨迹投影视频。配对、分类和放行参数见 [协议](../../configs/lp3/protocol.json)，独立划分见 [划分清单](../../configs/lp3/splits.json)。
