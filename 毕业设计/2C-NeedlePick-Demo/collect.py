"""Collect real Oracle episodes, preserve native and physical evidence and export repo format."""
import hashlib
import json
from pathlib import Path
import platform
import sys

from common import digest,dump,gym,initialize,np
from instrument import Episodes,episode_summary,layout,sample,STAGES


def main():
    cfg=json.loads(Path('configs/protocol.json').read_text())
    initialize(cfg['train_seeds'][0],cfg['torch_threads'])
    result={}
    try:
        env=gym.make('NeedlePick-v0')
        obs=env.reset()
        result=dict(runnable=True,entry_point=env.spec.entry_point,action_shape=env.action_space.shape,
                    observation_shape=np.asarray(obs['observation']).shape)
        env.close()
    except (AttributeError,ImportError,ModuleNotFoundError) as e:
        result=dict(runnable=False,entry_point=gym.spec('NeedlePick-v0').entry_point,error=f'{type(e).__name__}: {e}')
    dump(Path('evaluation/standard_needlepick.json'),result)
    outcomes=[]
    observations=[]
    actions=[]
    infos=[]
    manager=Episodes()
    try:
        for seed in cfg['demo_seeds']:
            env,obs=manager.start(seed)
            u=env.unwrapped
            assert u._activated==-1 and u._contact_constraint is None and env.spec.max_episode_steps==50
            initial=layout(env,obs)
            states=[{k:v.copy() for k,v in obs.items()}]
            episode_actions=[]
            episode_infos=[]
            trace=[]
            previous=None
            for step in range(1,51):
                action=env.get_oracle_action(obs)
                obs,reward,done,info=env.step(action.copy())
                hit=bool(info['is_success'])
                assert float(reward)==int(hit)-1
                assert bool(done)==bool(info.get('TimeLimit.truncated'))==(step==50)
                row=sample(env,obs,action,step,float(reward),hit,previous)
                previous=row['constraint']
                trace.append(row)
                states.append({k:v.copy() for k,v in obs.items()})
                episode_actions.append(action.copy())
                episode_infos.append(dict(info))
            outcome=episode_summary(trace)
            assert all(outcome['stages'][k] for k in ('grasped','lifted','grasp_then_goal','stable'))
            blob=np.asarray(episode_actions,dtype='<f8').tobytes()
            trace_id=hashlib.sha256(json.dumps([initial,trace],sort_keys=True).encode()).hexdigest()
            outcomes.append(dict(seed=seed,layout=initial,trace=trace,trace_sha256=trace_id,
                                 action_sha256=hashlib.sha256(blob).hexdigest(),**outcome))
            observations.append(states)
            actions.append(episode_actions)
            infos.append(episode_infos)
            print('Oracle complete',seed,'constraints',outcome['constraints_created'],flush=True)
    finally:
        manager.close()
    path=Path('demonstrations/oracle_repository_format.npz')
    np.savez_compressed(path,obs=np.asarray(observations,dtype=object),acs=np.asarray(actions),info=np.asarray(infos,dtype=object))
    numeric=Path('demonstrations/oracle_numeric_transitions.npz')
    np.savez_compressed(numeric,observation=np.asarray([[s['observation'] for s in ep] for ep in observations]),
        achieved_goal=np.asarray([[s['achieved_goal'] for s in ep] for ep in observations]),
        desired_goal=np.asarray([[s['desired_goal'] for s in ep] for ep in observations]),actions=actions,
        native_reward=[[r['reward'] for r in e['trace']] for e in outcomes],
        native_success=[[r['success'] for r in e['trace']] for e in outcomes])
    proof=Path('demonstrations/physical_trajectories.json')
    dump(proof,dict(rows=outcomes,policy='oracle'))
    dump(Path('demonstrations/manifest.json'),dict(episodes=len(outcomes),unique_layouts=len({r['layout']['signature'] for r in outcomes}),
        unique_actions=len({r['action_sha256'] for r in outcomes}),unique_trajectories=len({r['trace_sha256'] for r in outcomes}),
        transitions=sum(len(r['trace']) for r in outcomes),full_success=sum(r['stages']['stable'] for r in outcomes),
        stages={k:sum(r['stages'][k] for r in outcomes) for k in STAGES},recreated_after_activation=manager.recreated,
        python=sys.version,platform=platform.platform(),config_sha256=digest(Path('configs/protocol.json')),
        standard_entry_probe=result,files={str(p):digest(p) for p in (path,numeric,proof)}))


if __name__=='__main__':main()
