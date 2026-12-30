#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
if [[ ! -f demonstrations/manifest.json ]]; then
  "$py" -u prepare.py >logs/prepare.log 2>&1
fi
"$py" freeze.py >logs/freeze.log 2>&1
"$py" -u train_org.py 73500 --smoke >logs/smoke.log 2>&1
"$py" -u evaluate_org.py random evaluation/baseline_random.json >logs/random.log 2>&1 &
rand=$!
"$py" -u evaluate_org.py oracle evaluation/baseline_oracle.json >logs/oracle.log 2>&1 &
oracle=$!
"$py" -u train_org.py 73501 >logs/train.log 2>&1
"$py" -u evaluate_org.py initial evaluation/baseline_initial.json --model checkpoints/seed_73501/step_000000.pt >logs/initial.log 2>&1
wait "$rand"
wait "$oracle"
"$py" -u report.py >logs/report.log 2>&1
"$py" -u render.py >logs/render.log 2>&1
