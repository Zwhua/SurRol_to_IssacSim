# 3C 多布局抓取有限预算扩展

[锁定协议](EXPERIMENT_PROTOCOL.md) · [恢复审计](RESUME_AUDIT.md) · [训练报告](TRAINING_REPORT.md) · [六个检查点](CHECKPOINT_COMPARISON.md) · [独立评价](VALIDATION_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md) · [阶段决策](FINAL_DECISION.md)

[完整学习曲线](figures/learning_curve_0_to_30000.pdf) · [分阶段结果](figures/stage_comparison.pdf) · [布局分布](figures/layout_success_distribution.pdf) · [代表轨迹](figures/representative_trajectories.pdf) · [视频核验清单](evaluation/video_verification.json)

[典型成功](videos/30000_720028_successful.mp4) · [大正偏航成功](videos/30000_720002_successful.mp4) · [典型失败](videos/30000_720018_incomplete.mp4) · [约束枚举复核](evaluation/constraint_probe.json)

从项目根目录执行以下命令，在同层新目录复现完整的 30,000 步运行。使用现有 SurRoL Conda 环境和历史阶段锁定代码。计划使用 3B 的演示文件与 30 个开发验证布局。封存清单只用于排重。

    mkdir -p 3C-rerun/{checkpoints,logs,evaluation,figures,videos,configs,demonstrations,.tmp,.cache}
    cp 3C-RandomLayout-Extension/{*.py,*.sh,EXPERIMENT_PROTOCOL.md,RESUME_AUDIT.md,README.md} 3C-rerun/
    cp 3C-RandomLayout-Extension/configs/protocol.json 3C-rerun/configs/
    cp 3B-RandomLayout-DDPGBC/demonstrations/* 3C-rerun/demonstrations/
    bash 3C-rerun/run.sh

25,000 与 30,000 步的 .pt 文件用于冻结推理，对应 .training.pt 包含优化器、累积归一化、两池、在线记录、随机数及下一回合种子。两部分按文件哈希配对。重开回合时，环境由同一个种子初始化。训练状态档案应来自可信的本实验输出。
