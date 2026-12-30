#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
"$py" finish.py
bash render_examples.sh
"$py" -u record_training_hit.py
for v in videos/*.mp4; do
  ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of json "$v" >"${v%.mp4}.json"
done
"$py" - <<'PY'
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


choices = read('evaluation/video_selection.json')
for kind in ('trained_failure', 'trained_success', 'oracle'):
    rendered = Path(f'evaluation/video_{kind}.json')
    if kind == 'oracle':
        reference = read('evaluation/baseline_oracle.json')
        probe = Path('videos/oracle_same_layout.json')
    else:
        choice = choices[kind]
        if choice is None:
            continue
        checkpoint = Path(choice['checkpoint'])
        reference = read(f'evaluation/{checkpoint.parent.name}_{checkpoint.stem}.json')
        probe = Path(f'videos/ddpg_{choice["step"]}_{kind.split("_")[1]}.json')
    row, = read(rendered)['rows']
    expected = next(entry for entry in reference['rows'] if entry['seed'] == row['seed'])
    assert row['layout']['signature'] == expected['layout']['signature']
    assert [step['success'] for step in row['trace']] == [step['success'] for step in expected['trace']]
    np.testing.assert_allclose([step['error_mm'] for step in row['trace']],
                               [step['error_mm'] for step in expected['trace']], rtol=0, atol=1e-5)
    stream, = read(probe)['streams']
    assert int(stream['nb_frames']) == row['steps'] + 1
    print(f'Verified {kind} seed {row["seed"]}: {stream["nb_frames"]} frames match evaluation')
training_replay = Path('evaluation/video_training_first_hit.json')
if training_replay.exists():
    row = read(training_replay)
    stream, = read('videos/training_first_hit_replay.json')['streams']
    assert int(stream['nb_frames']) == len(row['errors_mm']) + 1 and row['success_steps']
PY
