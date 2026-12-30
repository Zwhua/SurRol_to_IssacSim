#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" - <<'PY'
import json
from pathlib import Path
from common import digest

for filename in ('configs/locked_sha256.json', 'configs/analysis_sha256.json'):
    for name, expected in json.loads(Path(filename).read_text()).items():
        assert digest(Path(name)) == expected, name
PY
if [[ ! -e evaluation/selection.json ]]; then
  "$py" -u select_models.py | tee logs/selection.log
fi
if [[ ! -e evaluation/test_layout_gate.json ]]; then
  "$py" -u layout_gate.py 2>&1 | tee logs/test_layout_gate.log
fi
"$py" -u evaluate_all.py
"$py" -u reports.py
"$py" -u render_evidence.py
"$py" -u reports.py --accept
