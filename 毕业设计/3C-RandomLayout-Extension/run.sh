#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" -u audit.py >logs/layout_audit.log 2>&1
"$py" -u train_org.py 73501 >logs/train.log 2>&1
"$py" -u report.py >logs/report.log 2>&1
"$py" -u render.py >logs/render.log 2>&1
