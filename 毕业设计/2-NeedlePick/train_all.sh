#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
pids=()
for group in ddpg her; do test ! -e "logs/$group"; done
for group in ddpg her; do
  "$py" -u train_pick.py "$group" >"logs/train_$group.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
exit "$status"
