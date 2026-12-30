# 1A · 手术针到达的 DDPG 工程验收

在 `NeedleReachRL-v0` 中验证在线交互、原仓库 DDPG 更新、检查点保存与独立推理。短跑用单个训练种子和有限步数。独立推理所用的三个种子仅用于 1A 工程验收，1B 另行确定验证和最终测试条件。

## 验收结果

**1A 工程验收通过。** 最终运行目录为 [`needle_reach_1A_pass`](results/needle_reach_1A_pass/)。12 轮训练共采集 600 步，前 100 步为随机预热，后 500 步由 Actor 加高斯探索产生。完成 200 组 Actor/Critic 更新。Actor 的 122,025 个参数和 Critic 的 123,099 个参数发生变化，更新日志和网络参数均为有限数值。首批损失复核值与实际记录一致。[训练摘要](results/needle_reach_1A_pass/training_summary.json) · [损失复核](results/needle_reach_1A_pass/first_update_loss_check.json)

初始和短跑后模型分别在新进程加载。固定样本的动作输出与保存前完全一致，推理期间权重及归一化统计逐项相同。两个模型在同一组三个独立种子中均为 **0/3 原生到达成功**。短跑采到的 600 步奖励全为 −1，因此尚无学习成功的证据。[初始模型推理](results/needle_reach_1A_pass/initial_inference.json) · [短跑后模型推理](results/needle_reach_1A_pass/trained_inference.json)

在两条 PyTorch CPU 线程下，训练循环约 27.5 秒，端到端约 21.8 步/秒，单独统计 `env.step()` 约 56.4 次/秒，更新约 162 组/秒，训练进程峰值内存约 1,029 MiB。重置场景约占训练循环的 54%。这些数字涵盖短跑中的环境重置和在线更新，正式预算另计验证、存盘与视频开销。[完整核验](results/needle_reach_1A_pass/verification.json)

- 两段视频以 5 FPS 记录同一预定种子。各含初始帧和完整 50 步，视频中的距离使用未缩放毫米。[初始模型视频](results/needle_reach_1A_pass/initial.mp4) · [短跑后模型视频](results/needle_reach_1A_pass/trained.mp4)
- 前序尝试用于修复旧版 PyTorch 检查点元数据兼容、Gym 渲染模式及 FFmpeg 选择。四次同种子训练的回放数组、抽样索引和更新日志完全一致。[同种子复验](results/needle_reach_1A_pass/same_seed_repeat.json)

## 运行

从工作区根目录执行：

```bash
bash 1A/run.sh needle_reach_check_02
```

`run.sh` 默认使用本机 `SurRoL` Conda 环境的 Python 3.7.16，可通过 `SURROL_PYTHON` 指定相同依赖的解释器。PyTorch CPU 版仅装在 `1A/.deps`，运行时由脚本加入模块搜索路径。已有依赖包括 Gym 0.15.6、PyBullet 3.0.9、NumPy 1.21.6、imageio 和 Pillow，视频检查使用 `ffprobe`。若需重建 `.deps`，进入 `1A` 后执行：

```bash
mkdir -p .deps .tmp
TMPDIR="$PWD/.tmp" /home/zwh/miniconda3/envs/SurRoL/bin/python -m pip \
  --disable-pip-version-check --no-cache-dir install --no-deps --target "$PWD/.deps" \
  'https://download-r2.pytorch.org/whl/cpu/torch-1.13.1%2Bcpu-cp37-cp37m-linux_x86_64.whl'
```

对应的软件包见 [PyTorch 官方 CPU 构建索引](https://download.pytorch.org/whl/cpu/torch/)。

新运行使用独立的 `results/<运行名>`。已存在的运行名会被拒绝，防止覆盖证据。脚本依次启动训练、初始模型推理、短跑后模型推理及核验四个进程。

## 算法一致性

- 直接调用 [仓库 DDPG 类](../SurRoL_code/Benchmark/state_based/rl/agents/ddpg.py)，沿用原 Actor、Critic、Adam 优化器和目标网络软更新。上游 `ddpg.yaml` 的 HER 采样配置不适用于纯 DDPG 验收，本入口显式以 `sampler=None` 创建 agent，并使用统一抽样的在线回放。DDPG 的 `update` 接收 `demo_buffer=None`。
- 回放保存传入 `env.step()` 的动作、环境返回的原始奖励与下一状态。归一化统计只使用在线采集的观测和原始目标。训练动作分为随机预热和 Actor 输出加原实现的高斯探索；保存无噪声 Actor 输出及最终实际动作之间的差值。训练和模型推理期间，调用 Oracle 会立即报错。
- 首次梯度更新用实际前向输出复核损失。Critic 使用经过范围裁剪的目标值和均方误差，Actor 使用负平均价值加动作平方惩罚。上游实现不在这一步使用 `done` 对目标值做掩码。本地入口原样保留该语义，将 50 步 Gym 截断与原生成功标志分别记录。
- 注册任务的 Actor 输入为 7 维机器人观测和 3 维目标，动作接口为 5 维。到达任务使偏航指令为零并锁定夹爪，实际控制的是位置。环境原生奖励为成功时 0、其他时 −1，目标距离阈值为未缩放 5 mm。训练和推理均执行完整的原生 50 步回合。

## 结果文件

| 文件 | 记录内容 |
|---|---|
| `config.json`、`manifest.json` | 运行配置、任务描述、依赖和源码及资产哈希 |
| `train_episodes.json`、`online_replay.npz`、`sample_indices.npy` | 逐回合摘要、实际在线交互及每次更新抽样索引 |
| `updates.json`、`first_update_loss_check.json` | 逐次更新损失和首批损失数值复核 |
| `training_summary.json` | 参数变化、动作计数、吞吐量及进程峰值内存 |
| `initial.pt`、`trained.pt` | 初始和短跑后权重、归一化统计、配置与动作复核样本 |
| `*_inference.json`、`*_trace_*.json`、`*.mp4` | 两个模型各自独立推理，保存相同条件下的轨迹，每个模型录制一个预定种子 |
| `verification.json` | 源码、回放、更新、检查点、独立进程及视频的核验结果 |

推进到抓取前还需经 1B 正式训练和独立测试验收。确定 1B 预算时使用 `training_summary.json` 的环境步进、每次更新及总耗时实测，并按正式的更新频率重新估算。1A 的三个推理回合用于核对工程流程。
