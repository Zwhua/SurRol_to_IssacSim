#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
if [[ ! -f evaluation/ddpgbc_000000.json ]]; then
 "$py" -u ../2-NeedlePick/evaluate_pick.py initial evaluation/ddpgbc_000000.json --model checkpoints/ddpgbc/step_000000.pt > logs/ddpgbc_prefill_eval.log 2>&1
fi
"$py" -u report.py
"$py" -u videos_demo.py
"$py" -u report.py --accept
