#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python_bin=${SURROL_PYTHON:-/home/zwh/miniconda3/envs/SurRoL/bin/python}
mkdir -p .cache/matplotlib .tmp results
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.deps"
export MPLCONFIGDIR="$PWD/.cache/matplotlib" XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
ffmpeg_bin=$(command -v ffmpeg)
command -v ffprobe >/dev/null
export IMAGEIO_FFMPEG_EXE="$ffmpeg_bin"
run_id=${1:-$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)}
if [[ ! "$run_id" =~ ^[0-9a-zA-Z_-]+$ ]]; then
  echo 'Run ID must contain only letters, digits, underscores or hyphens.' >&2
  exit 2
fi
out="$PWD/results/$run_id"
mkdir -- "$out"
cp config.json "$out/config.json"
"$python_bin" -u train.py "$out" 2>&1 | tee "$out/train.log"
"$python_bin" -u infer.py "$out" initial 2>&1 | tee "$out/initial_inference.log"
"$python_bin" -u infer.py "$out" trained 2>&1 | tee "$out/trained_inference.log"
"$python_bin" -u verify.py "$out" | tee "$out/verify.log"
