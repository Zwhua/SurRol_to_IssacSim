"""Independent frozen policy rollouts on the registered NeedlePickRL-v0."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from common import digest,dump
from evaluate_pick import rollout
from verify_train import CONFIG,read


def trace_hash(trace):
    return sha256(json.dumps(trace,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('case')
    args=p.parse_args()
    cfg=read(CONFIG)
    path=Path('evaluation/test_plan.json')
    plan=read(path)
    gate=read('evaluation/test_layouts.json')
    assert plan['locked_config_sha256']==digest(CONFIG)
    assert gate['plan_sha256']==digest(path)
    spec=plan['members'][args.case]
    model=Path(spec['path']) if 'path' in spec else None
    if model:assert digest(model)==spec['sha256']
    output=Path(f'evaluation/test_{args.case}.json')
    assert not output.exists()
    result=rollout(cfg,spec['policy'],cfg['test_seeds'],model)
    assert result['trials']==100 and result['unique_layouts']==gate['actual_distinct_layouts']
    assert result['checkpoint_sha256']==spec.get('sha256')
    for r in result['rows']:
        assert r['layout']==gate['layouts'][str(r['seed'])]
        r['trace_sha256']=trace_hash(r['trace'])
        r['action_sha256']=trace_hash([x['action'] for x in r['trace']])
    result.update(case=args.case,unique_trajectories=len({r['trace_sha256'] for r in result['rows']}),
                  unique_action_sequences=len({r['action_sha256'] for r in result['rows']}),
                  test_plan_sha256=digest(path),new_process=True)
    dump(output,result)
    print({k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':main()
