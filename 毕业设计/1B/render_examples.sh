#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
for kind in failure success; do
  read -r model seed step <<<"$($py -c 'import json,sys; item=json.load(open("evaluation/video_selection.json"))["trained_"+sys.argv[1]]; print(item["checkpoint"],item["seed"],item["step"]) if item else print()' "$kind")"
  if [[ -n $model ]]; then
    "$py" -u record.py trained "evaluation/video_trained_$kind.json" --model "$model" --seed "$seed" --video "videos/ddpg_${step}_$kind.mp4"
  fi
done
seed=$($py -c 'import json; print(json.load(open("evaluation/video_selection.json"))["oracle_comparison_seed"])')
"$py" -u record.py oracle evaluation/video_oracle.json --seed "$seed" --video videos/oracle_same_layout.mp4
