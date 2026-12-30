"""Reconstruct archived policy actions and verify each physical frame."""
import json
from pathlib import Path
import subprocess

from common import digest, dump, forbid_oracle, initialize, np
from evaluate_pick import overlay
from instrument import Episodes, layout, sample
from verify_train import read


def main():
    import imageio.v2 as imageio
    cfg=read('configs/protocol.json')
    initialize(cfg['train_seeds'][0],cfg['torch_threads'])
    choices=read('evaluation/video_selection.json')['videos']
    proof={}
    manager=Episodes(True)
    try:
        for name,spec in choices.items():
            base=read(f"evaluation/test_{spec['case']}.json")
            original=next(r for r in base['rows'] if r['seed']==spec['seed'])
            env,obs=manager.start(spec['seed'])
            forbid_oracle(env)
            scene=layout(env,obs)
            assert scene==original['layout']
            path=Path('videos')/(name+'.mp4')
            trace=[]
            prior=None
            dtype=np.float64 if base['policy']=='oracle' else np.float32
            with imageio.get_writer(str(path),fps=cfg['video_fps'],codec='libx264') as writer:
                writer.append_data(overlay(env.render('rgb_array'),spec['label'],spec['seed'],
                                           sample(env,obs,None,0,0,False,None)))
                for ref in original['trace']:
                    action=np.asarray(ref['action'],dtype=dtype)
                    obs,reward,done,info=env.step(action)
                    row=sample(env,obs,action,ref['step'],float(reward),bool(info['is_success']),prior)
                    prior=row['constraint']
                    for k in ('eef_world','tip_world','needle_world','waypoint_world','goal_mm','jaw_rad','lift_mm','action'):
                        np.testing.assert_allclose(row[k],ref[k],rtol=0,atol=1e-6,err_msg=f'{name} {ref["step"]} {k}')
                    for k in ('activated','constraint','bilateral','finger_counts','success','reward','stable_step'):
                        assert row[k]==ref[k],(name,ref['step'],k)
                    trace.append(row)
                    writer.append_data(overlay(env.render('rgb_array'),spec['label'],spec['seed'],row))
                assert done and len(trace)==50
            dump(Path('evaluation')/f'video_{name}.json',dict(layout=scene,origin=spec,trace=trace,
                 test_source_sha256=original['trace_sha256']))
            out=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                              'stream=codec_name,width,height,nb_frames','-of','json',str(path)])
            stream,=json.loads(out)['streams']
            assert int(stream['nb_frames'])==51
            proof[name]=dict(sha256=digest(path),exact_state_sequence=True,origin=spec,**stream)
            print('Verified video',name,flush=True)
    finally:
        manager.close()
    dump(Path('evaluation/video_verification.json'),proof)


if __name__=='__main__':main()
