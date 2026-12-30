"""Freeze actual layouts and collect consecutive successful demonstrations."""
from hashlib import sha256
import json
from pathlib import Path

from org_adapter import Episodes
from common import digest, dump, initialize, np
from instrument import episode_summary, layout, sample, STAGES

cfg=json.loads(Path('configs/protocol.json').read_text())


def layout_maps():
    maps={}
    groups={'demo':cfg['demo_candidates'], 'train':[cfg['train_seeds'][0]*10000+i for i in range(400)],
            'validation':cfg['validation_seeds'],
            'sealed':range(cfg['sealed_seed_start'],cfg['sealed_seed_start']+cfg['sealed_layout_count'])}
    manager=Episodes()
    try:
        for name,seeds in groups.items():
            maps[name]={}
            for seed in seeds:
                env,obs=manager.start(seed)
                maps[name][str(seed)]=layout(env,obs)
    finally:
        manager.close()
    signatures={k:{x['signature'] for x in v.values()} for k,v in maps.items()}
    assert all(len(v)==len(signatures[k]) for k,v in maps.items())
    assert len(set().union(*signatures.values()))==sum(map(len,signatures.values()))
    historical=set()
    for file in Path('../3A-RandomLayout/evaluation').glob('org_50_*.json'):
        historical.add(json.loads(file.read_text())['layout']['signature'])
    old=json.loads(Path('../3A-RandomLayout/evaluation/compatibility.json').read_text())
    historical.update(row['signature'] for row in old['attempts'])
    assert historical.isdisjoint(set().union(*signatures.values()))
    dump(Path('configs/sealed_final_layouts.json'),maps.pop('sealed'))
    dump(Path('configs/development_layouts.json'),maps)
    print('Layout counts:', {k:len(v) for k,v in signatures.items()}, flush=True)
    return maps


def collect(maps):
    manager=Episodes()
    states,actions,infos,trials=[],[],[],[]
    try:
        for seed in cfg['demo_candidates']:
            env,obs=manager.start(seed)
            initial=layout(env,obs)
            assert initial==maps['demo'][str(seed)]
            observations,moves,info_rows,trace=[obs],[],[],[]
            prev=None
            for step in range(1,51):
                action=env.get_oracle_action(obs)
                obs,reward,done,info=env.step(action.copy())
                hit=bool(info['is_success'])
                assert done==(step==50) and float(reward)==int(hit)-1
                observations.append(obs)
                moves.append(action)
                info_rows.append(dict(info))
                row=sample(env,obs,action,step,float(reward),hit,prev)
                prev=row['constraint']
                trace.append(row)
            outcome=episode_summary(trace)
            qualified=outcome['stages']['stable'] and outcome['stages']['close_contact']
            trial=dict(seed=seed,layout=initial,qualified=qualified,trace=trace,
                       observations=[{k:v.tolist() for k,v in o.items()} for o in observations], **outcome)
            trials.append(trial)
            if qualified:
                states.append(observations)
                actions.append(moves)
                infos.append(info_rows)
            print(seed,'qualified',qualified,'count',len(states),flush=True)
            if len(states)==30:break
    finally:
        manager.close()
    details=Path('demonstrations/physical_trajectories.json')
    dump(details,dict(rows=trials))
    manifest=dict(attempted=len(trials),episodes=len(states),full_success=len(states),transitions=50*len(states),
                  unique_layouts=len({t['layout']['signature'] for t in trials if t['qualified']}),
                  qualified_seeds=[t['seed'] for t in trials if t['qualified']],
                  stages={k:sum(t['stages'][k] for t in trials) for k in STAGES},files={})
    if states:
        repo=Path('demonstrations/oracle_repository_format.npz')
        numeric=Path('demonstrations/oracle_numeric_transitions.npz')
        np.savez_compressed(repo,obs=np.asarray(states,dtype=object),acs=np.asarray(actions),info=np.asarray(infos,dtype=object))
        np.savez_compressed(numeric,**{k:np.asarray([[o[k] for o in ep] for ep in states]) for k in states[0][0]},
           actions=actions,native_reward=[[r['reward'] for r in t['trace']] for t in trials if t['qualified']])
        manifest['files']={str(p):digest(p) for p in (repo,numeric,details)}
    dump(Path('demonstrations/manifest.json'),manifest)
    if len(states)<30:raise SystemExit('Demo gate: fewer than 30 qualified episodes')


if __name__=='__main__':
    initialize(cfg['train_seeds'][0],cfg['torch_threads'])
    collect(layout_maps())
