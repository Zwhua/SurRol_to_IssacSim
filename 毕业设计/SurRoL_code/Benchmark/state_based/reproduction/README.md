# SurRoL simulator reproduction

This procedure was verified under WSL2 using CPU rendering (Mesa llvmpipe).
It runs the `NeedleReachRL-v0` oracle controller and records the robot reaching
the target.

## Create the environment

From `Benchmark/state_based`:

```bash
conda env create -f reproduction/environment.yml
conda activate SurRoL
python -m pip install -e . --no-deps
```

The Robotics Toolbox package builds a local C/C++ extension and can take a few
minutes to install. A CUDA GPU is not required for this basic task.

## Record the task

Install `ffmpeg` on the host, then run:

```bash
conda activate SurRoL
MPLCONFIGDIR=/tmp/surrol-mpl \
python surrol/data/data_generation.py --env NeedleReachRL-v0 --video --seed 0
```

The output files are written to `surrol/data/video/`:

- `video_NeedleReachRL-v0.mp4`: H.264 simulation video.
- `data_NeedleReachRL-v0_random_1.npz`: actions, observations, and task info.

The `--seed` argument makes task initialization and the recorded trajectory
repeatable. The renderer may print that it uses Mesa llvmpipe; this is expected
when GPU access is unavailable.
