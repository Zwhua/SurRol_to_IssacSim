# NeedlePick 阶段 2A—2B 复现

在项目根目录运行下列命令，在同层新目录复跑。源任务、既有阶段和历史数据保持原样。复跑目录依赖既有 SurRoL Conda 环境、1A 的 PyTorch CPU 依赖、仓库代码、Matplotlib 和 ffmpeg／ffprobe。验证使用同一固定布局的 30 轮重复。

    mkdir -p 2-NeedlePick-rerun/{configs,checkpoints,logs,evaluation,figures,videos,.cache,.tmp}
    cp 2-NeedlePick/{*.py,*.sh,*.md} 2-NeedlePick-rerun/
    cp 2-NeedlePick/configs/{protocol.json,locked_sha256.json} 2-NeedlePick-rerun/configs/
    bash 2-NeedlePick-rerun/baselines.sh
    (
      source 2-NeedlePick-rerun/env.sh
      "$py" -u probe.py
      "$py" -u gate.py
    )
    bash 2-NeedlePick-rerun/train_all.sh
    bash 2-NeedlePick-rerun/finalize.sh

每组训练真实轨迹为 logs/组名/physical_trajectory.jsonl.gz，在线回放为 online_replay.npz，逐更新日志为 updates.jsonl。每轮初始状态及阶段事件在 episodes.jsonl，机器人的夹爪、针标记和末端位置跟随逐步记录。evaluation/ 保存独立验证与视频回放逐步数据，图表同时输出 PDF 和 PNG。

- [实验协议](EXPERIMENT_PROTOCOL.md) · [任务机制](TASK_MECHANISM_REPORT.md) · [HER 核查](HER_COMPATIBILITY_REPORT.md) · [基线](BASELINE_REPORT.md)
- [训练报告](TRAINING_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md) · [阶段结论](STAGE_ACCEPTANCE.md)
- [学习曲线](figures/learning_and_validation.pdf) · [训练阶段](figures/training_stages.pdf) · [验证阶段](figures/validation_stage_completion.pdf) · [针和末端轨迹](figures/representative_needle_and_tip.pdf)
- [Word 阶段汇报](2A—2B手术针抓取结果汇报.docx) · [六段视频的逐步核验](evaluation/video_verification.json)
- [Oracle 完整抓取](videos/oracle_grasp.mp4) · [纯 DDPG 20,000 步验证](videos/ddpg_failure.mp4) · [HER 20,000 步验证](videos/her_failure.mp4)
- [纯 DDPG 首次训练夹持](videos/ddpg_training_grasp.mp4) · [HER 首次训练夹持](videos/her_training_grasp.mp4) · [HER 15,000 步无约束抬升](videos/her_unguided_lift.mp4)
