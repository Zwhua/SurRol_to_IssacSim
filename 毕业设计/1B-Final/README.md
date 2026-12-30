# 1B-Final 复现入口

任务 NeedleReachRL-v0，三个正式种子和验收协议见 [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md)。本目录独立于 1A、1B 和 1B-HER。三组训练先完成，再锁定验证选模和启用封存布局。默认使用 Anaconda 的 SurRoL 环境，复用 1A 锁定的 PyTorch CPU 依赖。

在相邻新目录复跑，保留当前结果。

    mkdir -p 1B-Final-rerun/{configs,checkpoints,logs,evaluation,figures,videos,.cache,.tmp}
    cp 1B-Final/{*.py,*.sh,EXPERIMENT_PROTOCOL.md,PROTOCOL_AMENDMENT.md} 1B-Final-rerun/
    cp 1B-Final/configs/{protocol.json,locked_sha256.json,analysis_sha256.json} 1B-Final-rerun/configs/
    bash 1B-Final-rerun/train_all.sh
    bash 1B-Final-rerun/finish_all.sh

需要 Python、Gym、PyBullet、NumPy、PyTorch 及 Matplotlib 的既有环境，以及 ffmpeg 和 ffprobe。诊断和正式过程均保留日志与真实轨迹。测试结果每组存为独立 JSON，已完成的测试组在复跑汇总时直接复用。选择文件和测试布局核查文件按冻结顺序生成。

## 已完成结果

- [Word 阶段汇报](1B-Final阶段结果汇报.docx) · [训练报告](TRAINING_REPORT.md) · [封存测试报告](EVALUATION_REPORT.md) · [正式验收](FINAL_ACCEPTANCE.md)
- [三种子学习曲线](figures/learning_by_seed.pdf) · [平均曲线与种子波动](figures/learning_mean_variability.pdf) · [历史诊断对照](figures/historical_diagnostics.pdf)
- [封存成功率](figures/test_success_comparison.pdf) · [最终误差分布](figures/test_final_error_distribution.pdf) · [末步与保持率](figures/test_success_and_hold.pdf) · [实测末端轨迹](figures/test_end_effector_trajectory.pdf)
- [种子 71254 成功视频](videos/success_71254.mp4) · [种子 71255 成功视频](videos/success_71255.mp4) · [种子 71256 成功视频](videos/success_71256.mp4)
- 以种子 71254 的成功视频为参照，同布局还有 [Oracle](videos/oracle.mp4)、[随机策略](videos/random.mp4) 和 [初始 Actor](videos/untrained_71254.mp4) 的视频。六段视频均逐步核对动作、末端位置、误差、奖励及原生成功标志。续作时只补齐未完成的视频重放，训练和封存测试均使用原记录。 [视频核验](evaluation/video_verification.json)
