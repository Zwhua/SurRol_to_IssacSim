"""Replay the locked 3B training prefix and extend to 30,000 steps."""
from collections import Counter
from pathlib import Path
import argparse
import fcntl
import gzip
import json
import resource
import subprocess
import sys
import time

from common import digest,dimensions,dump,forbid_oracle,initialize,np,parameter_vector,save_checkpoint,torch
from her_replay import AuditedSampler,repository_buffer,to_episode,weights_digest
from org_adapter import Episodes
from instrument import STAGES,episode_summary,layout,sample
from method import InspectedDDPGBC,prefill
from train import OnlineReplay
from state import archive, check_model, prefix


def run(seed,cfg,out):
    group=f'seed_{seed}'
    initialize(seed,cfg['torch_threads'])
    manifest=json.loads(Path('demonstrations/manifest.json').read_text())
    for name,h in manifest['files'].items():assert digest(Path(name))==h
    assert manifest['full_success']==cfg['demo_count']==30
    prefill_config=dict(cfg,demo_seeds=manifest['qualified_seeds'])
    managers=Episodes()
    expected_layouts=json.loads(Path('configs/development_layouts.json').read_text())['train']
    paths=Path('checkpoints')/group
    paths.mkdir()
    start=time.monotonic()
    try:
        env,probe=managers.start(seed)
        dims=dimensions(env,probe)
        assert dims['obs']==19 and dims['act']==5 and env.spec.max_episode_steps==50
        space=env.action_space
        space.seed(seed+1)
        sampler=AuditedSampler(env,cfg['experiment_her'],seed+2)
        params=dict(dims,act_rand_sampler=space.sample)
        agent=InspectedDDPGBC(params,sampler,cfg['agent'])
        initial=weights_digest(agent.state_dict())
        initial_a=parameter_vector(agent.actor)
        initial_c=parameter_vector(agent.critic)
        expert=repository_buffer(dims,cfg,sampler)
        expert.source='demo'
        mixed=repository_buffer(dims,cfg,sampler)
        mixed.source='mixed'
        prefill(mixed,agent,prefill_config,False)
        prefill(expert,agent,prefill_config,True)
        demo_count=expert.current_size
        prefill_norm_draws=np.stack(sampler.records)
        sampler.records.clear()
        np.save(out/'prefill_normalizer_draws.npy',prefill_norm_draws)
        assert demo_count==manifest['episodes'] and prefill_norm_draws.shape==(demo_count,50,5)
        initial_path=paths/'step_000000.pt'
        save_checkpoint(initial_path,agent,cfg,dims,probe,0,0)
        checked_models={0:check_model(initial_path,0)}
        updates=0
        optimization=[]
        norms=[]
        first={}
        stages=Counter()
        seen_layouts=set()
        native_endpoints=0
        hits=0
        elapsed=0

        def validate(point,online):
            model=paths/f'step_{point:06d}.pt'
            save_checkpoint(model,agent,cfg,dims,probe,updates,online)
            if point<=20000:
                checked_models[point]=check_model(model,point)
            if point<20000:
                return
            if point>20000:
                archive(model,agent,mixed,expert,sampler,replay,space,env,managers,updates)
            with Path('.tmp/validation.lock').open('a') as lock,(out/f'eval_{point:06d}.log').open('w') as log:
                fcntl.flock(lock,fcntl.LOCK_EX)
                command=[sys.executable,'-u','evaluate_org.py','trained',
                         f'evaluation/{group}_{point:06d}.json','--model',str(model)]
                subprocess.run(command,
                               stdout=log,stderr=subprocess.STDOUT,check=True)

        with (out/'updates.jsonl').open('w',buffering=1) as update_log:
            replay=OnlineReplay(cfg['train_budget'],dims,cfg['batch_size'],seed+2)
            with (out/'episodes.jsonl').open('w',buffering=1) as eps, gzip.open(out/'physical.jsonl.gz','wt',compresslevel=3) as raw:
                for index in range(cfg['train_budget']//50):
                    tick=time.monotonic()
                    epseed=seed*10000+index
                    env,obs=managers.start(epseed)
                    forbid_oracle(env)
                    init=layout(env,obs)
                    assert init == expected_layouts[str(epseed)]
                    seen_layouts.add(init['signature'])
                    trace=[]
                    prior=None
                    warm=replay.size<cfg['warmup_steps']
                    for step in range(1,51):
                        noiseless=None if warm else agent.get_action(obs,noise=False)
                        action=space.sample() if warm else agent.get_action(obs,noise=True)
                        nxt,reward,done,info=env.step(action.copy())
                        hit=bool(info['is_success'])
                        assert bool(done)==bool(info.get('TimeLimit.truncated'))==(step==50)
                        assert float(reward)==int(hit)-1
                        replay.add(obs,action,reward,nxt,hit,done,done,epseed,step,noiseless)
                        row=sample(env,nxt,action,step,float(reward),hit,prior)
                        prior=row['constraint']
                        hits+=hit
                        for key in ('approach','aligned','grasped','lifted','success'):
                            if row[key] and key not in first:
                                first[key]=replay.size
                                print('FIRST',key,replay.size,flush=True)
                        trace.append(row)
                        obs=nxt
                    period=to_episode(replay.data,replay.size-50,replay.size)
                    mixed.store_episode(period)
                    assert mixed.n_transitions_stored==manifest['transitions']+replay.size
                    agent.update_normalizer(period)
                    record=sampler.records.pop()
                    record[:,0]=index+demo_count
                    norms.append(record)
                    if not warm:
                        for _ in range(cfg['updates_per_episode']):
                            agent.row={}
                            agent.update(mixed,expert)
                            online_draw,demo_draw=sampler.records
                            sampler.records.clear()
                            optimization.append(np.stack((online_draw,demo_draw)))
                            updates+=1
                            assert all(np.isfinite(v) for v in agent.row.values())
                            assert all(torch.isfinite(p).all().item() for p in agent.parameters())
                            update_log.write(json.dumps(dict(update=updates,step=replay.size,
                               mixed_prefill_draws=int((online_draw[:,0]<demo_count).sum()),
                               mixed_relabeled=int((online_draw[:,2]>=0).sum()),demo_relabeled=int((demo_draw[:,2]>=0).sum()),
                               mixed_her_zero=int(((online_draw[:,2]>=0)&(online_draw[:,3]==0)).sum()),
                               demo_her_zero=int(((demo_draw[:,2]>=0)&(demo_draw[:,3]==0)).sum()),**agent.row),allow_nan=False)+'\n')
                        assert all(int(state['step'])==updates*2 for opt in (agent.actor_optimizer,agent.critic_optimizer) for state in opt.state.values())
                    outcome=episode_summary(trace)
                    native_endpoints+=int(outcome['final_native'])
                    stages.update({k:int(v) for k,v in outcome['stages'].items()})
                    elapsed+=time.monotonic()-tick
                    eps.write(json.dumps(dict(step=replay.size,seed=epseed,initial=init,**outcome),allow_nan=False)+'\n')
                    raw.write(json.dumps(dict(seed=epseed,initial=init,trace=trace),allow_nan=False)+'\n')
                    if replay.size%1000==0:print(f'step={replay.size} cycles={updates} native={hits} stages={dict(stages)}',flush=True)
                    if replay.size%cfg['checkpoint_interval']==0:
                        validate(replay.size,replay.size)
                    if replay.size==20000:
                        eps.flush()
                        raw.flush()
                        update_log.flush()
                        prefix(out,replay,optimization,norms,checked_models)
            np.savez_compressed(out/'online_replay.npz',**{k:v[:replay.size] for k,v in replay.data.items()})
            np.save(out/'online_normalizer_draws.npy',np.stack(norms))
        a_delta=int(torch.count_nonzero(parameter_vector(agent.actor)-initial_a))
        c_delta=int(torch.count_nonzero(parameter_vector(agent.critic)-initial_c))
        assert a_delta>0 and c_delta>0
        np.savez_compressed(out/'optimization_draws.npz',draws=np.stack(optimization))
        counters=dict(agent.audit)
        dump(out/'summary.json',dict(method='ddpgbc',seed=seed,initial_weights_sha256=initial,demo_episodes=demo_count,demo_steps=manifest['transitions'],
              online_steps=replay.size,actor_changed_parameters=a_delta,critic_changed_parameters=c_delta,
              cycles=updates,counts=counters,training_seconds=elapsed,wall_seconds=time.monotonic()-start,
              peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,first=first,native_success_steps=hits,stages=dict(stages),
              unique_training_layouts=len(seen_layouts), native_endpoint_episodes=native_endpoints,
              rebuilds=managers.recreated, config_sha256=digest(Path('configs/protocol.json'))))
    finally:
        managers.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int)
    args=p.parse_args()
    cfg=json.loads(Path('configs/protocol.json').read_text())
    for name,expected in json.loads(Path('configs/locked_sha256.json').read_text()).items():assert digest(Path(name))==expected,name
    assert args.seed in cfg['train_seeds'] and cfg['train_budget']==30000
    out=Path('logs')/f'seed_{args.seed}'
    out.mkdir()
    run(args.seed,cfg,out)


if __name__=='__main__':main()
