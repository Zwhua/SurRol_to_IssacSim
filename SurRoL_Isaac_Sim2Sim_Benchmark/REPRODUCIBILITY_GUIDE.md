# 本地复现

请在原工作区下的独立副本执行，保留同级 毕业设计 和 Isaac-Surgical-Research。原工作区 Git 记录在 reproducibility/parent.txt。研究使用自己的 Git 仓库和 research/sim2sim 分支。独立目录的 fde6a50 为核心评估，337b84d 为早期重训协议，6f60314 加入 FD/FJ，9532fd1 汇集训练、接口路径修复和消融。部分脚本在执行后才提交，提交号是代码快照，不能当成逐次启动的时间证明。原始日志按时间保留。

## 先复核已有数据

在 WSL 成果目录执行。训练学习器读取毕业设计/1A/.deps 的 PyTorch。Python 软件清单见 reproducibility/system.txt。

```bash
export PATH=$HOME/miniconda3/envs/SurRoL/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MPLCONFIGDIR=$PWD/.cache
python experiment_scripts/audit.py
python analysis/verify.py
python analysis/results.py
python analysis/figures.py
python analysis/tables.py
python analysis/video.py
```

results 由原始轨迹生成结果。figures、video 导入 results 也会重建派生表，仅在复现副本运行。图使用 Windows 微软雅黑，视频需 ffmpeg。analysis/format.py 与 office.mjs 分别在 Windows 随附 Python 和 Node 环境运行。Office 脚本和训练桥接中包含本机绝对路径，迁机时改为实际路径。Word 和 PDF 为同源排版。

## 重新采样

新副本只带代码、环境、配置和 checkpoints，创建空的原始输出目录及 benchmark_cases 三个分区。不要清空本归档。已有轨迹按文件跳过，已有训练输出以排他方式创建。run.py 参数依次为任务串、正式工况数和策略串。先做源端，再做目标端。

```bash
python experiment_scripts/run.py RFP 0 AOU
python experiment_scripts/run.py R 200 A
python experiment_scripts/run.py P 200 A
python experiment_scripts/run.py RFP 10 OUN
SERIES=D python experiment_scripts/supp.py F 20 A
SERIES=J python experiment_scripts/supp.py F 20 A
for s in 911 912 913; do python experiment_scripts/train.py "$s"; done
for s in 1911 1912 1913 2911 2912 2913; do python experiment_scripts/train_pick.py "$s"; done
python experiment_scripts/export.py B
python experiment_scripts/export_pick.py B
python experiment_scripts/check_train.py
python experiment_scripts/check_pick.py
```

Windows 原生入口见 run.ps1。使用 F 盘 W2Isaac/sim/python.bat，复制 physics_only.kit 和历史扁平 USD 至独立临时目录。若系统禁止执行未签名 UNC 脚本，按本机策略使用已核准的 PowerShell 命令执行文件中各行，将根目录设为成果目录的绝对路径。原始调用顺序先运行 run.py RFP 0 AX（固定任务仍执行一次），再运行 run.py RP 200 A。其余入口使用相同 Kit 环境，将最后的 Python 文件改为 suite.py、train.py、train_pick.py、ablation.py，均不带参数。待训练结束在 WSL 运行 export.py I 与 export_pick.py I，再用 Kit 启动 check_train.py 与 check_pick.py。训练用的 WSL 路径写在 environments/scripts/local 的两个 server/bridge 脚本中。实际运行含并发，工作集与耗时随负载变化。

## 数据解释

每条评估轨迹包含开始结束 Unix 时间、模型哈希、原始关节向量、观测、双指接触、抓取标志、动作和误差。第 0 帧为重置后，之后 50 帧为决策边界。step_s 是纯 step 调用累计值。训练步、优化更新、配置、检查点分开存于 training_logs。实际随机种子来自目录名数字，episode seed 取 7000000+100×训练种子+回合序号。effective_config 沿用历史配置模板，其旧种子列表和预算字段不作为实际执行证据。以 learner.py、picklearning.py、integrity.json 和 steps.jsonl 为准。初始参数、逐步目标和文件完整性检查见 validation.log。

源文件快照通过 reproducibility 下的清单核对。Kit 目标端保留历史工程实现，修改范围包括读取新资产路径、显式输入 Reach 释放位姿与目标、传递对齐训练工况。固定和随机抓取的控制与约束沿用原工程。只有 friction.py 的开发消融改变材料。原代码中的版本差异见 diff 文件。
