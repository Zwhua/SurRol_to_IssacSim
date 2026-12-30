# SurRoL 平台复现代码

本目录包含本地下载的 GitHub 工程，参见[上游项目说明](上游项目说明.md)与[许可证](LICENSE)。其中 `Benchmark/state_based` 用于毕业设计，`Benchmark/vision_based`、`VPPV`、`Haptic_guidance` 和 `Data_driven_scene_simulation` 是同一工程自带的扩展模块。目录同时集中存放毕业设计使用的环境配置、十项任务录制入口及多种子评估代码。运行时使用工作区内的 SurRoL 源码和模型资产，保留内置控制器与物理设置。既有评估和归档脚本仍可引用原目录中的历史脚本。

| 文件 | 用途 |
|---|---|
| [environment.yml](environment.yml) | Conda 依赖配置 |
| [record_tasks.py](record_tasks.py) | 按原论文十项任务批量录制，可指定单项 |
| [record_task.py](record_task.py) | 单项录制、成功判定及 MP4 输出 |
| [evaluate_stability.py](evaluate_stability.py) | 对十项任务记录完整执行、保持和适用的释放后稳定结果 |

从工作区根目录运行。环境已存在时可直接激活，需要重建时使用 `conda env create -f SurRoL_code/environment.yml`，激活后执行 `python -m pip install -e SurRoL_code/Benchmark/state_based --no-deps`，并准备 `ffmpeg`。

```bash
conda activate SurRoL
export MPLCONFIGDIR=/tmp/surrol-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2

# 录制十项任务。增加 --env NeedleReachRL-v0 可只录制手术针到达。
python SurRoL_code/record_tasks.py --seed 0 --output-dir /tmp/surrol-paper-videos

# 每项任务评估 20 轮，输出逐轮数据、配置哈希及结果表。
python SurRoL_code/evaluate_stability.py --seeds 20 --workers 2 --output /tmp/surrol-paper-evaluation
```

平台的[任务注册](Benchmark/state_based/surrol/gym/__init__.py)、[任务实现](Benchmark/state_based/surrol/tasks/)、[机器人模型代码](Benchmark/state_based/surrol/robots/)和[仿真资产](Benchmark/state_based/surrol/assets/)均在 `Benchmark/state_based` 下。任务名、环境标识和已有视频见[十项任务清单](../SurRoL_output_video/任务清单.md)。这里的结果使用内置脚本控制器。
