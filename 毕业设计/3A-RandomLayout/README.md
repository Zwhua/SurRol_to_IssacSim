# 阶段 3A 随机布局抓取

[结论](FINAL_DECISION.md) · [源码对照](TASK_VARIANT_COMPARISON.md) · [航点失败诊断](ORACLE_FAILURE_ANALYSIS.md) · [多布局评价](RANDOM_LAYOUT_EVALUATION.md) · [DDPGBC 接口验证](RL_FEASIBILITY.md)

[原随机任务失败视频](videos/random_50_660001.mp4) · [org 随机任务成功视频](videos/org_50_670001.mp4) · [固定布局对照视频](videos/fixed_50_660001.mp4) · [同种子航点对比图](figures/waypoint_comparison.pdf) · [布局索引](evaluation/layouts.csv)

从项目根目录运行以下命令。新产物保存到同层独立目录，沿用已安装的 SurRoL Conda 环境。原始轨迹文件名包含变体、控制步数与种子。每步 pre 是决策前的实际观测、航点和判断，physical 是执行该动作后的物理量。成功与失败案例的视频均以相同实际种子重跑记录。

    mkdir -p 3A-rerun/{logs,evaluation,figures,videos,.cache,.tmp}
    cp 3A-RandomLayout/{*.py,*.sh} 3A-rerun/
    bash 3A-rerun/run.sh
    (
      source 3A-rerun/env.sh
      "$py" contacts.py
      "$py" compatibility.py
      "$py" probe.py org 670001 1 50 --video
      "$py" summarize.py
    )

可选的联网上游来源核查使用本目录 provenance.py。此次比对锁定的提交和各文件 blob ID 已保存于 evaluation/source_provenance.json。旧工作区的报告、检查点及训练结果沿用既有存档。
