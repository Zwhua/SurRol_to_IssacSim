# 3B 多布局抓取诊断实验

基于 org 随机布局任务，使用单个新种子运行 SurRoL 仓库 DDPGBC。实验协议、视频索引、训练日志及阶段验收均保存在本目录。

## 报告与数据

- [实验协议](EXPERIMENT_PROTOCOL.md) · [任务及训练配置](TASK_CONFIGURATION.md)
- [示范](DEMONSTRATION_REPORT.md) · [对照策略](BASELINE_REPORT.md) · [训练](TRAINING_REPORT.md)
- [多布局验证](VALIDATION_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md) · [阶段验收](STAGE_ACCEPTANCE.md)
- [论文图表](figures/training_and_validation.pdf) · [分阶段结果](figures/stage_completion.pdf) · [布局分布](figures/layout_and_error.pdf) · [实测轨迹对照](figures/representative_trajectories.pdf)
- [逐布局结果](evaluation/validation_layouts.csv) · [视频及轨迹核对](evaluation/video_verification.json)

## 独立复现

从仓库根目录执行下列命令，在同层新目录写入结果。沿用 SurRoL Conda 环境。源码、资产、数据、锁定配置由脚本核对 SHA-256。准备阶段依次核对实际布局，最终测试用途的清单仅含初态。预检与正式训练独立启动，全部开发评价由冻结推理子进程执行。

    mkdir -p 3B-rerun/{configs,demonstrations,checkpoints,logs,evaluation,figures,videos,.cache,.tmp}
    cp 3B-RandomLayout-DDPGBC/{*.py,*.sh,EXPERIMENT_PROTOCOL.md,TASK_CONFIGURATION.md} 3B-rerun/
    cp 3B-RandomLayout-DDPGBC/configs/protocol.json 3B-rerun/configs/
    bash 3B-rerun/run.sh
