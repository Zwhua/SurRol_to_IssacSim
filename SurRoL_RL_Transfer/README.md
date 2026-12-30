# SurRoL 双引擎重新训练

本目录在 WSL 的 SurRoL-SR-VPPV 下保存原生训练日志、逐回合轨迹和模型，同名 Windows 工作目录保存 Isaac 运行入口、Kit 日志和核验结果副本。状态见 JOURNAL.md。阶段性图表见 reports。训练过程中只读取完整配对，尚未完成的终测不参与结论。

## 复现环境与入口

训练端使用 Ubuntu WSL 的 /home/zwh/miniconda3/envs/SurRoL/bin/python，加载毕业设计下 1A/.deps 的 PyTorch 1.13.1 CPU，以及原版 SurRoL 的 DDPG、Actor、Critic、Normalizer、HER 采样和回放。物理端使用 Windows 的 F:/W2Isaac/sim/python.bat 和本目录 environments 下的任务、控制器与场景。通过子进程标准输入输出传递真实动作与仿真观测，无网络服务。目录名称和两端相对路径需与上述一致。使用单一 Kit 实例。原模块的散列见每个运行的 freeze.json。

### 到达任务

在与 WSL 源码版本一致的 Windows 工作目录，PowerShell 执行 ./run.ps1 smoke 跑独立工程检查，./run.ps1 full 执行正式三种子。训练中不要再次启动。参数和收敛定义见 PLAN.md。训练记录在 WSL 的 runs/<种子>。文件名 B 指 PyBullet，I 指 Isaac。分阶段写入轨迹 npz、逐回合元数据 json 和模型 pt。JSON 中的 updates 为累计更新次数，ret 为原生稀疏回报。两端各自独立在线更新。优先报告同预算末次权重，和原 1B-Final 的验证择优策略区别标注。验证与训练交错、互不更新，重复布局按配对报告。测试只比较最终模型，禁止根据测试结果回调参数。

在 WSL 目录依次运行以下命令即可复算。summarize.py 调用 audit.py 重算奖励、轨迹摘要和训练完成后的 HER 抽样。check_models.py 独立加载保存参数和归一化，使用 NumPy 验证动作。retention.py 输出到达后偏离和末段移动。Python 解释器设为上面的 SurRoL 环境。

    python summarize.py
    python check_models.py
    python retention.py

把 reports 从 WSL 复制回 Windows 工作目录，执行 python plot.py 生成曲线。汇总含训练耗时和交互吞吐。计时包含进程间通信与环境重置，排除验证、启动和轨迹归档，不能当作两引擎裸物理步耗时。验证曲线只展示已集齐 30 个配对布局的点，训练滚动平均不使用未来回合。checkpoint 的原始输出与抽样核查保存在各种子目录。

### 抓针扩展

见 PICK_PLAN.md。实现独立于 Reach 的配对训练程序 pick_learner.py 和 pick_server.py。固定和多布局均从头训练，使用原始 DDPGBC 双池与相同的 Bullet 示范。程序中的 88001、88002 为两种任务的独立试跑。WSL 的 pick_unit.py 仅检查 Bullet 端学习更新。待上个 Kit 退出，Windows 用 ./run_pick.ps1 smoke 做真实跨引擎试跑，WSL 用 python pick_audit.py 88001 88002 验证。通过后分别用 fixed、random 参数执行正式实验。每次只允许一份训练进程。重启前先检查缺失回合和散列。

### 进度与核验
到达任务完整报告见 REACH_RESULTS.md。抓针试跑已通过，正式批次由 pipeline.ps1 串行管理。请先检查现有任务状态，避免重复启动。各任务完整性以各自 done.json、pick_audit.py、dual_her_check.py 和 pick_models.py 同时通过为准。汇总命令在 WSL 独立目录依次执行 python pick_summary.py、python pick_models.py、python pick_reset.py。复制 reports 后在 Windows 执行 python pick_plot.py。pick_summary.py 可输出进行中的配对数据，不能代替完成检查。
 
pick_diagnostics.csv 的 failure 是按优先级互斥的回合分类。依次判断完整抓取、无接触、未建约束、最高提升不足、末步无约束、末步距离未达标、末五步未保持。initial_gap_mm 仅写在 I 行，表示同一对回合的初始针标记点距离。pick_pairs.csv 的区间仅表示单个已训练模型对布局重采样的不确定性，不包含再训练方差。固定模型重复重置不计算布局区间。

## 最终交付
打开 [RESULTS.md](RESULTS.md) 查看验收结果。历史步骤描述运行时序，所有正式任务均已完成。复核不需重新训练。抓针正式种子 72411 72412 72413 73501 73502 73503 作为命令行参数分别传给 WSL 的 pick_audit.py 和 dual_her_check.py，再执行 split_check.py。Windows 用 refresh_pick.ps1 更新抓针 CSV 和图，运行 python overview.py 与 python final_stats.py。诊断文件需保留。

重现实验请另存归档后使用干净的输出目录，已有数据会触发回放恢复。随机布局的真实入口为 recover_random.ps1，采用修复日志粘连的 pick_transport.py。原始 pipeline.ps1 不含此修复。可使用 run_transport.ps1 fixed 和 run_transport.ps1 random 分别训练，一次一个 Kit。补充实验先在 WSL 执行 export_control.py，将 control 复制至 Windows，并将 pick_runs/73501/I_val_0100_*.npz 复制到 control/validation，再依次启动 run_control.ps1 和 run_random_control.ps1。诊断会覆盖同名诊断输出。训练和测试不读取这些控制实验结果。
