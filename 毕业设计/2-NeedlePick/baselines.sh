#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
pids=()
for policy in oracle random initial; do
  "$py" -u evaluate_pick.py "$policy" "evaluation/baseline_$policy.json" >"logs/baseline_$policy.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"
