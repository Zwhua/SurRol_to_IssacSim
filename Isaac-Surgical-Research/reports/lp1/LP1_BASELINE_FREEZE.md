# LP1-0 Reach 基线冻结

基准分支 `isaac-local-windows`，HEAD `70f69edf5fd284971dd9602d60e5d98b2b76e3a8`。冻结时研究目录尚为未跟踪状态，仓库还有既有历史变更。采用独立压缩快照保全研究成果，逐项校验归档内 SHA-256。

固定 Isaac 构建 `5.1.0-rc.19+release.26219.9c81211b.gl`、CPU PhysX、renderer-free Kit、Windows/WSL JSON 桥、原版 PSM USD 和驱动，以及 Reach 5,000 步模型、配置、训练、评价和原始日志。单独记录 checkpoint、Actor 权重和 Normalizer 张量字节哈希。

独立回归进程复载 5,000 步 Actor 和 Normalizer，500 个真实 NeedleReach 步，Final 与 Hold5 均为 10/10，无梯度更新，正常退出。

[Git 状态](../../runs/lp1/reach-worktree.txt) · [归档](../../runs/lp1/reach-baseline.tar.gz) · [文件 SHA-256](../../runs/lp1/reach-sha256.json) · [模型 SHA-256](../../runs/lp1/reach-model-sha256.json) · [回归评价](../../runs/local/lp1-reach-regression/episodes.json)

