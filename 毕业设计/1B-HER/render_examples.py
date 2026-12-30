"""Record validation trajectories and verify they reproduce the measured outcomes."""

import json
from pathlib import Path
import subprocess
import sys

from common import np, dump

STAGE = 'seed_71251'
HERE = Path('.')
PURE = Path('../1B')


def read(path):
    return json.loads(path.read_text())


def main():
    selections = read(HERE / 'evaluation/video_selection.json')
    for label, target in selections.items():
        if target is None:
            continue
        is_pure = label == 'pure_ddpg_same_layout'
        folder = PURE if is_pure else HERE
        step, seed = target['step'], target['seed']
        checkpoint = folder / 'checkpoints' / STAGE / f'step_{step:06d}.pt'
        mp4 = HERE / 'videos' / f'{label}.mp4'
        path = HERE / 'evaluation' / f'video_{label}.json'
        if is_pure:
            # The upstream 1B video helper uses its own config relative to 1B.
            command = [sys.executable, '-u', 'record.py', 'trained', str(path.resolve()),
                       '--model', str(checkpoint.resolve()), '--seed', str(seed), '--video', str(mp4.resolve())]
        else:
            command = [sys.executable, '-u', 'evaluate_her.py', str(path),
                       '--model', str(checkpoint), '--seed', str(seed), '--video', str(mp4)]
        log_path = HERE / 'logs' / f'video_{label}.log'
        with log_path.open('w') as log:
            subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        actual = read(path)['rows'][0]
        original = read(folder / 'evaluation' / f'{STAGE}_step_{step:06d}.json')
        reference = next(row for row in original['rows'] if row['seed'] == seed)
        assert actual['layout']['signature'] == reference['layout']['signature']
        assert [x['success'] for x in actual['trace']] == [x['success'] for x in reference['trace']]
        np.testing.assert_allclose([x['error_mm'] for x in actual['trace']],
                                   [x['error_mm'] for x in reference['trace']], atol=1e-5, rtol=0)
        probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                 '-show_entries', 'stream=codec_name,width,height,nb_frames', '-of', 'json', str(mp4)])
        stream, = json.loads(probe)['streams']
        assert int(stream['nb_frames']) == actual['steps'] + 1
        dump(mp4.with_suffix('.json'), dict(stream, seed=seed, checkpoint_step=step,
             first_success=actual['first_success_step'], final_success=actual['final_success'],
             hold_last5=actual['hold_last5'], validation_trace_matched=True))
        print(f'Verified {label} at seed {seed}, checkpoint {step}, {stream["nb_frames"]} frames')


if __name__ == '__main__':
    main()
