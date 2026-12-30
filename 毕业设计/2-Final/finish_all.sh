#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" - <<'PY'
import json
from pathlib import Path
from common import digest
for fname in ('configs/locked_sha256.json','configs/analysis_sha256.json'):
    for name,value in json.loads(Path(fname).read_text()).items():
        assert digest(Path(name))==value,name
PY
if [[ ! -f evaluation/test_layouts.json ]]; then
  "$py" -u freeze.py
fi
"$py" -u test_all.py
"$py" -u report.py
"$py" -u render_final.py
"$py" -u report.py --accept
