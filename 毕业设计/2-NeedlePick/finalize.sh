#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" -u summarize_pick.py
"$py" -u videos_pick.py
"$py" -u summarize_pick.py --accept
