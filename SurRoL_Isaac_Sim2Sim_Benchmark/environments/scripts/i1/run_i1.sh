#!/usr/bin/env bash
# Run from a reviewed native Linux host. Each invocation retains its own logs.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
scripts="$root/scripts/i1"
mkdir -p "$root/runs/I1"
I1_RUN=$(mktemp -d "$root/runs/I1/$(date +%Y%m%dT%H%M%S)-XXXXXX")
export I1_RUN
echo "$I1_RUN"
"$scripts/00_host_probe.sh" "$I1_RUN"
"$scripts/network_probe.sh" "$I1_RUN"
python3 - "$I1_RUN/host.json" <<'PY'
import sys,json
d=json.load(open(sys.argv[1]))
if d['automated_gate']!='ELIGIBLE_FOR_REVIEW': raise SystemExit('BLOCKED: '+', '.join(d['reasons']))
PY
run_logged() {
    local name=$1 rc=0
    shift
    "$@" >"$I1_RUN/$name.log" 2>&1 || rc=$?
    echo "$rc" >"$I1_RUN/$name.exit"
    return "$rc"
}
rc=0
"$scripts/01_setup_environment.sh" || rc=$?
echo "$rc" >"$I1_RUN/install.exit"
[[ $rc == 0 ]] || exit "$rc"
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
bin="$root/.venv-i1/bin"
run_logged compatibility timeout 600 "$bin/isaacsim" isaacsim.exp.compatibility_check --no-window --/app/quitAfter=60
if ! grep -Fq 'System checking result: PASSED' "$I1_RUN/compatibility.log"; then
    echo "Checker did not report PASSED; inspect $I1_RUN/compatibility.log" >&2
    exit 4
fi
run_logged kit-empty timeout 900 "$bin/python" "$scripts/02_isaac_empty_scene.py"
run_logged isaaclab-physx timeout 900 "$bin/python" "$scripts/03_isaaclab_physx_smoke.py" --device cuda:0
commit=6e47534f7d412e4be523116f250c992a63146883
asset="$root/third_party/orbit-surgical/$commit/psm_col.usd"
if [[ ! -f "$asset" ]]; then
    mkdir -p "$(dirname "$asset")"
    tmp=$(mktemp "$(dirname "$asset")/.download.XXXXXX")
    run_logged asset-download curl --fail --location "https://raw.githubusercontent.com/orbit-surgical/orbit-surgical/$commit/source/extensions/orbit.surgical.assets/data/Robots/dVRK/PSM/psm_col.usd" -o "$tmp"
    echo "5730339c3b806f17a5228c69b97464d0b3469888002f62fb23d9621f746347c8  $tmp" | sha256sum -c -
    ln "$tmp" "$asset"
fi
run_logged psm-smoke timeout 900 "$bin/python" "$scripts/05_psm_smoke.py" "$asset"
