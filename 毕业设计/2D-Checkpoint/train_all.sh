#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
mapfile -t seeds < <("$py" -c 'import json; print(*json.load(open("configs/protocol.json"))["train_seeds"], sep="\n")')
for seed in "${seeds[@]}"; do test ! -e "logs/seed_$seed"; done
pids=()
for seed in "${seeds[@]}"; do
  "$py" -u ../2-Final/train_final.py "$seed" >"logs/train_$seed.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
exit "$failed"
