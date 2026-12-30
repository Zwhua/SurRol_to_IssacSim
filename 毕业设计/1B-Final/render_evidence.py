"""Re-run matched test layouts and compare each recorded action and tip position."""
import json
from pathlib import Path
import subprocess
import sys

from common import digest, dump, np
from evaluate_final import read


def main():
    choices=read('evaluation/video_selection.json')['videos']
    proof={}
    for name,example in choices.items():
        group,seed=example['group'],example['seed']
        policy,_,member=group.partition('_')
        baseline=read(f'evaluation/test_{group}.json')
        expected=next(r for r in baseline['rows'] if r['seed']==seed)
        mp4=Path(f'videos/{name}.mp4')
        data=Path(f'evaluation/video_{name}.json')
        if not data.exists():
            command=[sys.executable,'-u','evaluate_final.py','test',policy,str(data),'--seed',str(seed),
                     '--video',str(mp4)]
            if member:
                command+=['--member',member]
            with Path(f'logs/video_{name}.log').open('a') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        video=read(data)
        assert video['checkpoint_sha256']==baseline['checkpoint_sha256']
        row,=video['rows']
        assert row['layout']['signature']==expected['layout']['signature']
        for key in ('action','tip_world','error_mm'):
            np.testing.assert_allclose([v[key] for v in row['trace']],
                                       [v[key] for v in expected['trace']],atol=1e-5,rtol=0)
        for key in ('success','reward','step'):
            assert [v[key] for v in row['trace']]==[v[key] for v in expected['trace']]
        report=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
               '-show_entries','stream=codec_name,width,height,nb_frames','-of','json',str(mp4)])
        stream,=json.loads(report)['streams']
        assert int(stream['nb_frames'])==row['steps']+1
        proof[name]=dict(path=str(mp4),seed=seed,group=group,sha256=digest(mp4),**stream)
    dump(Path('evaluation/video_verification.json'),dict(selection_sha256=digest(Path('evaluation/selection.json')),videos=proof))
    print('Playback method reproduced every selected episode:',list(proof))


if __name__=='__main__':
    main()
