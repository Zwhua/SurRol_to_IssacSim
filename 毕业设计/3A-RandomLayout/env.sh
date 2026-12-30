#!/usr/bin/env bash
stage_path=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$stage_path/../1A/.deps:$stage_path/../1A:$stage_path/../1B:$stage_path/../1B-HER:$stage_path/../2-NeedlePick:$stage_path/../2C-NeedlePick-Demo:$stage_path/../2-Final"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
export XDG_CACHE_HOME="$stage_path/.cache" MPLCONFIGDIR="$stage_path/.cache/matplotlib" TMPDIR="$stage_path/.tmp"
export IMAGEIO_FFMPEG_EXE=$(command -v ffmpeg)
py=${SURROL_PYTHON:-/home/zwh/miniconda3/envs/SurRoL/bin/python}
cd -- "$stage_path"
