#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" - <<'PY'
from pathlib import Path
from common import digest
from verify_train import read
for name,expected in read('configs/locked_sha256.json').items():
    assert digest(Path(name))==expected,name
for name,expected in read('configs/report_sha256.json').items():
    assert digest(Path(name))==expected,name
PY
if [[ ! -f evaluation/test_layouts.json ]]; then
  "$py" -u select_models.py
fi
"$py" -u ../2-Final/test_all.py
"$py" -u report_2d.py
"$py" -u replay_videos.py
"$py" -u report_2d.py --accept
