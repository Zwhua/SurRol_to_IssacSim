#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
seeds=(71254 71255 71256)
for seed in "${seeds[@]}"; do test ! -e "logs/seed_$seed"; done
pids=()
for seed in "${seeds[@]}"; do
  "$py" -u train_final.py "$seed" >"logs/train_$seed.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"
