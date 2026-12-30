# 3D 最终独立评价

[冻结协议](EXPERIMENT_PROTOCOL.md) · [模型与归一化](MODEL_FREEZE_MANIFEST.json) · [封存布局](TEST_LAYOUT_MANIFEST.json)

[最终评价报告](FINAL_EVALUATION_REPORT.md) · [失败与异常核查](FAILURE_ANALYSIS.md) · [核心实验收口](EXPERIMENT_CLOSURE.md) · [逐布局结果](evaluation/per_layout.csv) · [视频索引](evaluation/video_verification.json)

[Word 最终实验总结报告](3D最终实验总结报告.docx) · [代表成功回放](videos/trained_730048.mp4) · [代表失败回放](videos/trained_730018.mp4)

从仓库根目录执行以下命令，在独立同级目录复现。沿用现有 SurRoL Conda 环境及历史模型、任务源码、物理资产和封存布局。先冻结再启动四个独立评价进程，随后核查轨迹、统计并渲染代表回合。

    mkdir -p 3D-rerun/{logs,evaluation,figures,videos,.cache,.tmp}
    cp 3D-Final-Evaluation/{*.py,*.sh,EXPERIMENT_PROTOCOL.md} 3D-rerun/
    bash 3D-rerun/run.sh

[成功率与区间](figures/complete_success_comparison.pdf) · [操作阶段](figures/stage_completion.pdf) · [末距分布](figures/final_error_distribution.pdf) · [针位姿及目标布局](figures/needle_pose_and_success.pdf)
