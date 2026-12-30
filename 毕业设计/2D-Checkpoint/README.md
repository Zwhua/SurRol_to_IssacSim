# 阶段 2D 复现与结果索引

毕业设计《面向典型操作任务的手术机器人强化学习与仿真验证研究》。

使用既有 SurRoL Conda 环境、前序 1A 的 PyTorch CPU 依赖、2-Final 的训练与核验入口、Matplotlib 及 FFmpeg。当前目录只写本轮成果，前序实验供读取。下列命令从项目根目录运行，复跑成果保存到同级新目录。已有结果可直接通过报告索引查看。

    mkdir -p 2D-Checkpoint-rerun/{configs,checkpoints,logs,evaluation,figures,videos,demonstrations,.tmp,.cache}
    cp 2D-Checkpoint/{*.sh,*.py,EXPERIMENT_PROTOCOL.md} 2D-Checkpoint-rerun/
    cp 2D-Checkpoint/configs/*.json 2D-Checkpoint-rerun/configs/
    cp 2D-Checkpoint/demonstrations/* 2D-Checkpoint-rerun/demonstrations/
    (
      source 2D-Checkpoint-rerun/env.sh
      "$py" -u historical.py 15000
      "$py" -u historical.py 20000
      "$py" -u probe_layout.py
    )
    bash 2D-Checkpoint-rerun/train_all.sh
    bash 2D-Checkpoint-rerun/finish_all.sh

- [冻结协议](EXPERIMENT_PROTOCOL.md) · [历史诊断](HISTORICAL_FAILURE_ANALYSIS.md) · [训练报告](TRAINING_REPORT.md)
- [检查点选择](CHECKPOINT_COMPARISON.md) · [正式对照](EVALUATION_REPORT.md) · [验收](FINAL_ACCEPTANCE.md) · [随机化可行性](RANDOM_LAYOUT_FEASIBILITY.md)
- [历史轨迹](figures/historical_72413_trajectories.pdf) · [学习曲线](figures/training_learning_curves.pdf) · [检查点验证](figures/validation_checkpoint_success.pdf) · [正式成绩对比](figures/best_vs_last_formal.pdf)
- [历史 15,000 步成功](videos/historical_72413_15000_success.mp4) · [历史 20,000 步失败](videos/historical_72413_20000_failure.mp4) · [全部代表性视频及逐步核验索引](evaluation/video_verification.json)
- [72421 末次模型](videos/last_72421_success.mp4) · [72422 末次模型](videos/last_72422_success.mp4) · [72422 验证最优模型](videos/best_72422_success.mp4) · [72423 末次模型](videos/last_72423_success.mp4)
- [正式测试启动恢复记录](logs/test_launcher_recovery.md)
