#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
cd "$project"
out=${I1_RUN:?set by run_i1.sh}
set -C
exec >"$out/install.log" 2>&1
python3 - "$project/scripts/i1" <<'PY'
import sys
sys.path.insert(0,sys.argv[1])
from host_gate import collect
host=collect()
if host['automated_gate']!='ELIGIBLE_FOR_REVIEW': raise SystemExit(f"BLOCKED: {host['reasons']}")
PY
[[ ${I1_HOST_REVIEWED:-} == yes ]] || { echo 'Review model, free memory, tested driver, SSD and network first'; exit 3; }
[[ $EUID != 0 ]] || { echo 'Run as an ordinary project user'; exit 3; }
commit=e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
lab="$project/third_party/IsaacLab"
if [[ ! -e "$lab" ]]; then
    git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git "$lab"
fi
[[ $(git -C "$lab" rev-parse HEAD) == "$commit" ]]
[[ -z $(git -C "$lab" status --porcelain --untracked-files=normal) ]]
export UV_PROJECT_ENVIRONMENT="$project/.venv-i1" UV_CACHE_DIR="$project/.cache-i1/uv" UV_PYTHON_INSTALL_DIR="$project/.cache-i1/python"
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME
uv sync --project "$lab" --locked --no-dev --python 3.12 --extra isaacsim
py="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip freeze --python "$py" > "$out/requirements-lock.txt"
cp "$lab/uv.lock" "$out/upstream-uv.lock"
"$py" - "$commit" "$out" <<'PY'
import sys,torch,json,importlib.metadata as md
from pathlib import Path
d=dict(python=sys.version,interpreter=sys.executable,isaacsim=md.version('isaacsim'),isaaclab=md.version('isaaclab'),commit=sys.argv[1],torch=torch.__version__,wheel_cuda=torch.version.cuda,cuda=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
(Path(sys.argv[2])/'environment.json').write_text(json.dumps(d,indent=2))
if not(sys.version_info[:2]==(3,12) and d['isaacsim']=='6.2.0.0' and d['torch'].split('+')[0]=='2.11.0' and d['cuda'] and d['wheel_cuda']=='13.0'): raise SystemExit(d)
PY
