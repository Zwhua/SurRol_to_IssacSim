# 1B · NeedleReachRL-v0 纯 DDPG

协议见 [实验协议](EXPERIMENT_PROTOCOL.md) 及 [口径补充](PROTOCOL_CLARIFICATION.md)。当前执行范围为验证基线与 20,000 步诊断。

从工作区根目录运行训练入口：

```bash
bash 1B/run_diagnostic.sh
```

入口读取已生成的验证集基线。如果需要重新运行基线，可在新工作副本中运行以下命令：

```bash
source 1B/env.sh
for policy in random oracle untrained; do
  "$py" -u evaluate.py "$policy" "evaluation/baseline_$policy.json"
done
"$py" baseline_gate.py
```

`env.sh` 只读复用 1A 下的 PyTorch CPU 依赖及 DDPG 适配。回放、验证和模型均写到 1B。诊断目录或检查点目录已存在时，先将它们归档再运行，避免覆盖。脚本默认运行验证集，最终测试的 `--split test` 留待正式模型冻结后执行。

单次诊断后，从工作区根目录执行 `bash 1B/finalize.sh` 生成结果报告、学习曲线及视频。视频重放后会与原验证轨迹核对各步误差和成功标志。`evaluation/video_selection.json` 记录用于视频的模型检查点和场景种子。
