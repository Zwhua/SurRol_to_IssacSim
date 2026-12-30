"""Isolated evaluation with independent physical-constraint enumeration."""
from collections import Counter
from pathlib import Path
import argparse
import json
import org_adapter
import evaluate_pick
import instrument
from common import digest,dump,bullet

def read(path):return json.loads(Path(path).read_text())

class CheckedEpisodes(instrument.Episodes):
    def start(self,seed):
        print(f'BEGIN seed={seed}',flush=True)
        env,obs=super().start(seed)
        assert instrument.layout(env,obs)==layouts[str(seed)],seed
        assert not physical_ids(env)
        self.seed=seed
        return env,obs

def physical_ids(env):
    u=env.unwrapped
    ids=[]
    for i in range(bullet.getNumConstraints()):
        cid=bullet.getConstraintUniqueId(i)
        info=bullet.getConstraintInfo(cid)
        if (info[0],info[2],info[4])==(u.psm1.body,u.obj_id,bullet.JOINT_FIXED):
            ids.append(cid)
    return ids

def sample(env,obs,action,step,reward,hit,prev):
    row=instrument.sample(env,obs,action,step,reward,hit,prev)
    ids=physical_ids(env)
    row['physical_constraint_ids']=ids
    row['constraint_matches']=ids==([] if row['constraint'] is None else [row['constraint']])
    if step==50:print('END',flush=True)
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('policy')
    p.add_argument('--video-seed',type=int)
    args=p.parse_args()
    frozen=read('MODEL_FREEZE_MANIFEST.json')
    assert args.policy in frozen['policies']
    for path,h in frozen['sources'].items():assert digest(Path(path))==h,path
    for stage in ('3B-RandomLayout-DDPGBC','3C-RandomLayout-Extension'):
        base=Path('..')/stage
        for path,h in read(base/'configs/locked_sha256.json').items():assert digest(base/path)==h,path
    assert digest(Path('TEST_LAYOUT_MANIFEST.json'))==frozen['layout_manifest_sha256']
    layout_data=read('TEST_LAYOUT_MANIFEST.json')
    layouts=layout_data['layouts']
    entry=frozen['models'].get(args.policy)
    model=Path(entry['path']) if entry else None
    if model:assert digest(model)==entry['sha256']
    evaluate_pick.Episodes=CheckedEpisodes
    evaluate_pick.sample=sample
    key=args.policy if args.video_seed is None else f'{args.policy}_{args.video_seed}'
    target=Path('evaluation')/(key+'.json')
    assert not target.exists(),target
    video=Path('videos')/(key+'.mp4') if args.video_seed else None
    result=evaluate_pick.rollout(frozen['config'],args.policy,
        [args.video_seed] if args.video_seed else layout_data['seeds'],model,video,key)
    dump(target,result)
