#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
pids=()
for method in bc ddpgbc; do test ! -e "logs/$method"; done
for method in bc ddpgbc; do
 "$py" -u train_demo.py "$method" >"logs/train_$method.log" 2>&1 &
 pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
 if ! wait "$pid"; then status=1; fi
done
exit "$status"
