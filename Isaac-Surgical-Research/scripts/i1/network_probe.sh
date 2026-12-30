#!/usr/bin/env bash
set -uC
exec > "${1:?}/network_probe.log" 2>&1
for url in https://api.github.com/repos/isaac-sim/IsaacLab/git/ref/tags/v3.0.0 https://pypi.org/simple/usd-core/ https://pypi.nvidia.com/isaacsim/ https://download.pytorch.org/whl/cu130/torch/ https://raw.githubusercontent.com/orbit-surgical/orbit-surgical/6e47534f7d412e4be523116f250c992a63146883/source/extensions/orbit.surgical.assets/data/Robots/dVRK/PSM/psm_col.usd https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/Environments/Simple_Room/simple_room.usd; do
    echo "$url"
    curl -sSLI --connect-timeout 6 --max-time 20 -o /dev/null -w 'HTTP %{http_code}\n' "$url"
    echo "curl_exit=$?"
done
