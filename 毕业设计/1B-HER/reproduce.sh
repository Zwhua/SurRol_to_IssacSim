#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
test ! -e logs/preflight && test ! -e logs/seed_71251
"$py" -u preflight.py | tee logs/preflight_console.log
"$py" -u persist_and_train.py | tee logs/training_console.log
