#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" baseline_gate.py
"$py" -u train_ddpg.py --seed 71251 | tee logs/diagnostic_71251.log
