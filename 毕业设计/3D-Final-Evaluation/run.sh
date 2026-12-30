#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" freeze.py
pids=()
for policy in random oracle initial trained; do
  "$py" -u run.py "$policy" >"logs/$policy.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$py" -u report.py
