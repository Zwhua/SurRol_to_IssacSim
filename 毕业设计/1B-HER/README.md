# 1B-HER 实验材料

本目录为 NeedleReachRL-v0 单种子纯 DDPG 和仓库 DDPG+HER 的匹配诊断。纯 DDPG 历史实验存于相邻的 1B 目录，1A 提供既有 SurRoL 环境适配和 PyTorch 依赖。训练和验证使用 Python 3.7 运行。

从项目根目录复跑，使用相邻目录保存新产物。已有的 1A、1B 与 1B-HER 目录无需改动。

    mkdir -p 1B-HER-rerun/{.cache,.tmp,checkpoints,logs,evaluation,figures,videos}
    cp 1B-HER/{*.py,*.sh,EXPERIMENT_CONFIG.json,PROTOCOL_AMENDMENT.md,HER_IMPLEMENTATION_AUDIT.md,locked_sha256.json,pure_reference_sha256.json} 1B-HER-rerun/
    bash 1B-HER-rerun/reproduce.sh
    bash 1B-HER-rerun/finalize.sh

默认使用 /home/zwh/miniconda3/envs/SurRoL/bin/python，也可用 SURROL_PYTHON 指定相同依赖版本的解释器。产物生成依赖 ffmpeg、ffprobe 和 Matplotlib。末步、任一步、末五步保持分别记录。验证集固定为 520001–520030，最终测试种子从未进入本阶段评价器。

训练日志以 JSONL 保存，真实交互数据保存在 online_replay.npz。her_draws.npz 保存批次的回合索引、动作索引、未来目标索引、训练奖励及原目标奖励。未来目标索引 −1 表示维持原目标。归一化与优化器抽样分别存储。所有下标从零开始，未来目标状态可到达第 50 个状态。

首次运行的冻结入口在保存原始 NPZ 后尝试导出纯 DDPG 索引列表，导致退出时 HER 索引未保存。恢复脚本从既有真实轨迹和固定随机流重建索引，并逐批核对更新日志和四个模型的归一化。复跑入口使用适配后的写盘函数，冻结的训练与评价代码沿用原文件。恢复记录见 [persistence_recovery.json](logs/seed_71251/persistence_recovery.json)。
