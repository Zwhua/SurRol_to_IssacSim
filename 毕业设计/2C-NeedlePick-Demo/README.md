# 2C NeedlePick 示范辅助诊断

使用当前 SurRoL Conda 环境与相邻的 1A CPU PyTorch 依赖。两组真实工作过程分别保存在 logs/bc 与 logs/ddpgbc。唯一允许执行脚本的入口为 collect.py 和已有脚本基线。DDPGBC 在线轨迹、优化器日志、示范分池抽样索引、原始回放和验证均分开。模型优化方法由运行配置和逐步记录确认。检查点采用共用 DDPG 架构序列化，所在子目录区分训练方法。

保留当前材料，从工程根目录在同层新目录复现。

    mkdir -p 2C-NeedlePick-Demo-rerun/{configs,demonstrations,checkpoints,logs,evaluation,figures,videos,.cache,.tmp}
    cp 2C-NeedlePick-Demo/{*.py,*.sh,EXPERIMENT_PROTOCOL.md,METHOD_AUDIT.md} 2C-NeedlePick-Demo-rerun/
    cp 2C-NeedlePick-Demo/configs/{protocol.json,locked_sha256.json} 2C-NeedlePick-Demo-rerun/configs/
    (
      source 2C-NeedlePick-Demo-rerun/env.sh
      "$py" -u collect.py > logs/collect.log 2>&1
    )
    bash 2C-NeedlePick-Demo-rerun/run.sh
    bash 2C-NeedlePick-Demo-rerun/finalize.sh

独立推理、阶段阈值及激活状态复用 2A—2B 的代码。终结脚本先对模型、独立推理及原始训练数据做核查，再复现各选定视频。报告覆盖同一固定布局，不做不同任务或不同预算的训练效率比较。

- [实验协议](EXPERIMENT_PROTOCOL.md) · [方法审计](METHOD_AUDIT.md) · [示范证据](DEMONSTRATION_REPORT.md)
- [BC 对照](BC_BASELINE_REPORT.md) · [DDPGBC 训练](TRAINING_REPORT.md) · [六策略对照](COMPARISON_REPORT.md)
- [失败分析](FAILURE_ANALYSIS.md) · [阶段验收](STAGE_ACCEPTANCE.md)
- [学习曲线](figures/learning.pdf) · [阶段对照](figures/phase_comparison.pdf) · [BC 损失](figures/bc_loss.pdf)
- [两页 Word 汇报](2C手术针抓取示范辅助学习汇报.docx) · [五段视频的逐步核查](evaluation/video_verification.json)
- [Oracle 示范](videos/oracle_demo.mp4) · [BC-only 独立验证](videos/bc_independent.mp4) · [DDPGBC 独立成功](videos/ddpgbc_independent.mp4)
- [DDPGBC 首次带噪声训练抓取](videos/ddpgbc_first_training_grasp.mp4) · [DDPGBC 首次带噪声训练目标达成](videos/ddpgbc_training_native_goal.mp4)
