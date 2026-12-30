# 抓取任务正式复现与验收

本目录使用与 2C 相同的真实示范及 DDPGBC 算法。每个种子 20,000 步重新训练。固定选末次模型，完成后统一开展 11 个策略的 100 轮正式测试。旧阶段代码和产物只读。训练与测试须使用同一已有 SurRoL Conda 环境以及 1A 的 PyTorch CPU 依赖，输出图片和视频需要 Matplotlib、ffmpeg、ffprobe。

从项目根目录复跑，下列命令把新产物写入同层独立目录。

    mkdir -p 2-Final-rerun/{configs,demonstrations,checkpoints,logs,evaluation,figures,videos,.cache,.tmp}
    cp 2-Final/{*.py,*.sh,EXPERIMENT_PROTOCOL.md} 2-Final-rerun/
    cp 2-Final/configs/*.json 2-Final-rerun/configs/
    cp 2-Final/demonstrations/* 2-Final-rerun/demonstrations/
    bash 2-Final-rerun/train_all.sh
    bash 2-Final-rerun/finish_all.sh

训练回放、物理轨迹、每步优化器和采样索引见 logs/seed_*/。每个模型的完整检查点、验证、正式测试及视频核验分别归档。正式测试在全部训练及验证后开始。复跑报告时，已完整保存并核验的测试组复用原记录。

- [实验协议](EXPERIMENT_PROTOCOL.md) · [正式训练](TRAINING_REPORT.md) · [正式测试](EVALUATION_REPORT.md) · [阶段验收](FINAL_ACCEPTANCE.md)
- [失败阶段分析](FAILURE_ANALYSIS.md) · [多布局可行性](GENERALIZATION_FEASIBILITY.md)
- [学习曲线](figures/training_learning_curves.pdf) · [各策略完成率](figures/formal_success_comparison.pdf) · [阶段完成率](figures/stage_completion.pdf) · [最终误差](figures/final_error_comparison.pdf) · [BC 与 DDPGBC 的实际轨迹](figures/bc_ddpgbc_trajectory.pdf)
- [Word 汇报](2-Final手术针抓取正式验收汇报.docx) · [72411 成功](videos/ddpgbc_72411_success.mp4) · [72412 成功](videos/ddpgbc_72412_success.mp4) · [72413 失败](videos/ddpgbc_72413_failure.mp4)
- [Oracle 对照](videos/oracle.mp4) · [BC-only 对照](videos/bc.mp4) · [随机对照](videos/random.mp4) · [视频逐步核验](evaluation/video_verification.json)
