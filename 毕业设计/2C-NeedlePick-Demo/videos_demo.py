"""Replay selected original actions and verify the physical trajectory before publishing video."""
import json
from pathlib import Path
import subprocess

from common import digest, dump, forbid_oracle, initialize, np
from evaluate_pick import overlay
from instrument import Episodes, layout, sample
from audit_results import read
import gzip


def load_example(spec):
    if 'file' in spec:
        data=read(spec['file'])
        return next(r for r in data['rows'] if r['seed']==spec['seed'])
    with gzip.open('logs/ddpgbc/physical.jsonl.gz','rt') as f:
        return next(r for line in f for r in [json.loads(line)] if r['seed']==spec['seed'])


def main():
    import imageio.v2 as imageio
    config=read('configs/protocol.json')
    initialize(config['train_seeds'][0],config['torch_threads'])
    choose=read('evaluation/video_selection.json')
    proof={}
    manager=Episodes(True)
    try:
        for name,spec in choose.items():
            original=load_example(spec)
            env,obs=manager.start(spec['seed'])
            forbid_oracle(env)
            scene=layout(env,obs)
            init=original.get('layout') or original['initial']
            assert scene['signature']==init['signature']
            path=Path('videos')/(name+'.mp4')
            trace=[]
            prior=None
            if 'file' in spec:
                dtype=np.float64 if 'oracle' in spec['file'] or 'physical_trajectories' in spec['file'] else np.float32
            else:
                origin=spec['seed']-config['train_seeds'][0]*10000
                dtype=np.float32 if origin*50<config['warmup_steps'] else np.float64
            with imageio.get_writer(str(path),fps=config['video_fps'],codec='libx264') as writer:
                init_row=sample(env,obs,None,0,0,False,None)
                writer.append_data(overlay(env.render('rgb_array'),spec['label'],spec['seed'],init_row))
                for ref in original['trace']:
                    action=np.array(ref['action'],dtype=dtype)
                    obs,reward,done,info=env.step(action)
                    row=sample(env,obs,action,ref['step'],float(reward),bool(info['is_success']),prior)
                    prior=row['constraint']
                    for k in ('eef_world','tip_world','needle_world','waypoint_world','goal_mm','jaw_rad','lift_mm'):
                        np.testing.assert_allclose(row[k],ref[k],rtol=0,atol=1e-6,err_msg=f'{name} {ref["step"]} {k}')
                    for k in ('activated','constraint','bilateral','finger_counts','success','reward'):
                        assert row[k]==ref[k],(name,ref['step'],k)
                    trace.append(row)
                    writer.append_data(overlay(env.render('rgb_array'),spec['label'],spec['seed'],row))
                assert done and len(trace)==50
            dump(Path('evaluation')/f'video_{name}.json',dict(layout=scene,origin=spec,trace=trace))
            output=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                         'stream=codec_name,width,height,nb_frames','-of','json',str(path)])
            stream,=json.loads(output)['streams']
            assert int(stream['nb_frames'])==51
            proof[name]=dict(sha256=digest(path),exact_state_sequence=True,origin=spec,**stream)
            print('Verified',name,flush=True)
    finally:
        manager.close()
    dump(Path('evaluation/video_verification.json'),proof)


if __name__=='__main__':main()
