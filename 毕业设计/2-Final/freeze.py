"""Freeze exactly the end-of-budget models, then check the test initial states."""
from pathlib import Path

from common import digest,dump,initialize
from instrument import Episodes,layout
from verify_train import CONFIG,demo,read,verify


def main():
    for name,h in read('configs/locked_sha256.json').items():assert digest(Path(name))==h,name
    cfg=read(CONFIG)
    assert cfg['formal_checkpoint']==20000
    prior=read('../2C-NeedlePick-Demo/configs/protocol.json')
    assert all(cfg[k]==v for k,v in prior.items() if k not in ('stage','train_seeds'))
    d=demo()
    trained={}
    initial={}
    training={}
    for seed in cfg['train_seeds']:
        s,i,f=verify(seed,cfg,d)
        trained[str(seed)],initial[str(seed)],training[str(seed)]=f,i,s
        print('Training evidence checked for',seed,flush=True)
    hashes={info['weights_sha256'] for info in initial.values()}
    assert len(hashes)==3
    assert read('../2C-NeedlePick-Demo/logs/ddpgbc/summary.json')['initial_weights_sha256'] not in hashes
    paths={'bc':('../2C-NeedlePick-Demo/checkpoints/bc/step_006000.pt',6000),
           'ddpg':('../2-NeedlePick/checkpoints/ddpg/step_020000.pt',20000),
           'her':('../2-NeedlePick/checkpoints/her/step_020000.pt',20000)}
    assert read('../2C-NeedlePick-Demo/evaluation/results.json')['bc_selected']==6000
    members={'random':dict(policy='random'),'oracle':dict(policy='oracle')}
    for name,(p,point) in paths.items():
        members[name]=dict(policy='trained',path=p,sha256=digest(Path(p)),step=point)
    members.update({f'initial_{seed}':{**info,'policy':'initial'} for seed,info in initial.items()})
    members.update({f'ddpgbc_{seed}':{**info,'policy':'trained'} for seed,info in trained.items()})
    plan=Path('evaluation/test_plan.json')
    assert not plan.exists()
    dump(Path('evaluation/training_verified.json'),training)
    dump(plan,dict(locked_config_sha256=digest(CONFIG),members=members,training_seeds=cfg['train_seeds'],
                   training_steps=20000,expected_test_trials=100,model_rule='end of 20,000 steps'))
    gate=Path('evaluation/test_layouts.json')
    assert not gate.exists()
    initialize(cfg['train_seeds'][0],cfg['torch_threads'])
    manager=Episodes()
    try:
        observed={}
        for seed in cfg['test_seeds']:
            env,obs=manager.start(seed)
            observed[str(seed)]=layout(env,obs)
    finally:
        manager.close()
    signatures={r['signature'] for r in observed.values()}
    train_signatures=set(training[str(cfg['train_seeds'][0])]['signatures'])
    assert len(observed)==100 and signatures==train_signatures
    dump(gate,dict(plan_sha256=digest(plan),layouts=observed,actual_distinct_layouts=len(signatures),
                   physical_layout_overlap_with_training=len(signatures&train_signatures)))
    print('Test starts:',len(observed),'actual layouts:',len(signatures),flush=True)


if __name__=='__main__':main()
