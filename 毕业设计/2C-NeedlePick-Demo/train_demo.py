"""Run BC-only or DDPGBC with original optimizer methods and fixed diagnostic budgets."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import argparse
import fcntl
import gzip
import json
import resource
import subprocess
import sys
import time

from common import digest,dimensions,dump,forbid_oracle,initialize,np,parameter_vector,save_checkpoint,torch
from agents.bc import BC
from her_replay import AuditedSampler,repository_buffer,to_episode,weights_digest
from instrument import Episodes,STAGES,episode_summary,layout,sample
from method import InspectedDDPGBC,prefill
from train import OnlineReplay


def run(group,cfg,out):
    seed=cfg['train_seeds'][0]
    initialize(seed,cfg['torch_threads'])
    manifest=json.loads(Path('demonstrations/manifest.json').read_text())
    for name,h in manifest['files'].items():assert digest(Path(name))==h
    assert manifest['full_success']==len(cfg['demo_seeds'])==30
    managers=Episodes()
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
        rl=group=='ddpgbc'
        agent=InspectedDDPGBC(params,sampler,cfg['agent']) if rl else BC(params,sampler,SimpleNamespace(**cfg['agent']))
        initial=weights_digest(agent.state_dict())
        initial_a=parameter_vector(agent.actor)
        initial_c=parameter_vector(agent.critic)
        expert=repository_buffer(dims,cfg,sampler)
        expert.source='demo'
        if rl:
            mixed=repository_buffer(dims,cfg,sampler)
            mixed.source='mixed'
            prefill(mixed,agent,cfg,False)
        prefill(expert,agent,cfg,True)
        demo_count=expert.current_size
        prefill_norm_draws=np.stack(sampler.records)
        sampler.records.clear()
        np.save(out/'prefill_normalizer_draws.npy',prefill_norm_draws)
        assert demo_count==manifest['episodes'] and prefill_norm_draws.shape==(demo_count,50,5)
        save_checkpoint(paths/'step_000000.pt',agent,cfg,dims,probe,0,0)
        updates=0
        optimization=[]
        norms=[]
        first={}
        stages=Counter()
        hits=0
        elapsed=0

        def validate(point,online):
            model=paths/f'step_{point:06d}.pt'
            save_checkpoint(model,agent,cfg,dims,probe,updates,online)
            with Path('.tmp/validation.lock').open('a') as lock,(out/f'eval_{point:06d}.log').open('w') as log:
                fcntl.flock(lock,fcntl.LOCK_EX)
                subprocess.run([sys.executable,'-u','../2-NeedlePick/evaluate_pick.py','trained',
                                f'evaluation/{group}_{point:06d}.json','--model',str(model)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)

        with (out/'updates.jsonl').open('w',buffering=1) as update_log:
            if not rl:
                for i in range(1,cfg['bc_updates']+1):
                    tick=time.monotonic()
                    loss=agent.update(None,expert)
                    draw=sampler.records.pop()
                    optimization.append(draw)
                    updates+=1
                    elapsed+=time.monotonic()-tick
                    update_log.write(json.dumps(dict(update=i,**loss,**sampler.last),allow_nan=False)+'\n')
                    if i%cfg['bc_validation_interval']==0:
                        assert all(torch.isfinite(p).all().item() for p in agent.parameters())
                        validate(i,0)
            else:
                replay=OnlineReplay(cfg['train_budget'],dims,cfg['batch_size'],seed+2)
                with (out/'episodes.jsonl').open('w',buffering=1) as eps, gzip.open(out/'physical.jsonl.gz','wt',compresslevel=3) as raw:
                    for index in range(cfg['train_budget']//50):
                        tick=time.monotonic()
                        epseed=seed*10000+index
                        env,obs=managers.start(epseed)
                        forbid_oracle(env)
                        init=layout(env,obs)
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
                            for key in ('grasped','lifted','success'):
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
                        stages.update({k:int(v) for k,v in outcome['stages'].items()})
                        elapsed+=time.monotonic()-tick
                        eps.write(json.dumps(dict(step=replay.size,seed=epseed,initial=init,**outcome),allow_nan=False)+'\n')
                        raw.write(json.dumps(dict(seed=epseed,initial=init,trace=trace),allow_nan=False)+'\n')
                        if replay.size%1000==0:print(f'step={replay.size} cycles={updates} native={hits} stages={dict(stages)}',flush=True)
                        if replay.size%cfg['checkpoint_interval']==0:validate(replay.size,replay.size)
                np.savez_compressed(out/'online_replay.npz',**{k:v[:replay.size] for k,v in replay.data.items()})
                np.save(out/'online_normalizer_draws.npy',np.stack(norms))
        a_delta=int(torch.count_nonzero(parameter_vector(agent.actor)-initial_a))
        c_delta=int(torch.count_nonzero(parameter_vector(agent.critic)-initial_c))
        assert a_delta>0 and (c_delta>0)==rl
        np.savez_compressed(out/'optimization_draws.npz',draws=np.stack(optimization))
        counters=dict(agent.audit) if rl else dict(rl_actor=0,bc_actor=updates,bc_effective=updates,critic=0)
        dump(out/'summary.json',dict(method=group,initial_weights_sha256=initial,demo_episodes=demo_count,demo_steps=manifest['transitions'],
              online_steps=cfg['train_budget'] if rl else 0,actor_changed_parameters=a_delta,critic_changed_parameters=c_delta,
              cycles=updates,counts=counters,training_seconds=elapsed,wall_seconds=time.monotonic()-start,
              peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,first=first,native_success_steps=hits,stages=dict(stages),
              config_sha256=digest(Path('configs/protocol.json'))))
    finally:
        managers.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=('bc','ddpgbc'))
    args=p.parse_args()
    cfg=json.loads(Path('configs/protocol.json').read_text())
    for name,expected in json.loads(Path('configs/locked_sha256.json').read_text()).items():assert digest(Path(name))==expected,name
    out=Path('logs')/args.group
    out.mkdir()
    run(args.group,cfg,out)


if __name__=='__main__':main()
