"""Matched diagnostic training using repository DDPG and audited HER."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

from common import DDPG, bullet, digest, dimensions, dump, forbid_oracle, initialize, np, parameter_vector, save_checkpoint, torch
from her_replay import AuditedSampler, repository_buffer, to_episode, weights_digest
from instrument import Episodes, STAGES, episode_summary, layout, sample
from train import OnlineReplay


def check_lock():
    for name,value in json.loads(Path('configs/locked_sha256.json').read_text()).items():
        assert digest(Path(name))==value,name


def action_pair(agent, obs, warm, warm_space):
    if warm:return warm_space.sample(),None
    raw=agent.get_action(obs,noise=False)
    return agent.get_action(obs,noise=True),raw


def train(group,cfg,folder):
    seed=cfg['train_seeds'][0]
    initialize(seed,cfg['torch_threads'])
    use_her=group=='her'
    environments=Episodes()
    started=time.monotonic()
    first={k:None for k in ('grasped','lifted','success','grasp_then_goal')}
    elapsed=0
    updates=0
    successes=0
    stage_totals={k:0 for k in STAGES}
    norm_rows=[]
    norm_draws=[]
    optimization_draws=[]
    try:
        env,probe=environments.start(seed)
        assert bullet.getConnectionInfo()['connectionMethod']==bullet.DIRECT
        dims=dimensions(env,probe)
        horizon=env.spec.max_episode_steps
        budget=cfg['train_budget']
        assert horizon==50 and budget%horizon==0
        warm_space=env.action_space
        warm_space.seed(seed+1)
        sampler=AuditedSampler(env,cfg['experiment_her'],seed+2) if use_her else None
        agent=DDPG(dict(dims,act_rand_sampler=warm_space.sample),sampler,SimpleNamespace(**cfg['agent']))
        start={key:parameter_vector(getattr(agent,key)) for key in ('actor','critic')}
        init_hash=weights_digest(agent.state_dict())
        replay=OnlineReplay(budget,dims,cfg['batch_size'],seed+2)
        optimizer_buffer=repository_buffer(dims,cfg,sampler) if use_her else replay
        ckpts=Path('checkpoints')/group
        ckpts.mkdir()
        save_checkpoint(ckpts/'step_000000.pt',agent,cfg,dims,probe,0,0)
        observed_grasp=np.zeros(budget,dtype=bool)
        observed_lift=np.zeros(budget,dtype=bool)
        peak=0
        with (folder/'episodes.jsonl').open('w',buffering=1) as episodes_log, \
             (folder/'updates.jsonl').open('w',buffering=1) as update_log, \
             gzip.open(folder/'physical_trajectory.jsonl.gz','wt',compresslevel=3) as physical_log:
            for index in range(budget//horizon):
                t0=time.monotonic()
                episode_seed=seed*10000+index
                env,obs=environments.start(episode_seed)
                forbid_oracle(env)
                init=layout(env,obs)
                start_idx=replay.size
                warm=start_idx<cfg['warmup_steps']
                trace=[]
                previous=None
                for step in range(1,horizon+1):
                    action,raw=action_pair(agent,obs,warm,warm_space)
                    nxt,reward,done,info=env.step(action.copy())
                    hit=bool(info['is_success'])
                    assert bool(done)==bool(info.get('TimeLimit.truncated'))==(step==horizon)
                    assert float(reward)==int(hit)-1
                    np.testing.assert_array_equal(nxt['desired_goal'],obs['desired_goal'])
                    replay.add(obs,action,reward,nxt,hit,done,done,episode_seed,step,raw)
                    row=sample(env,nxt,action,step,float(reward),hit,previous)
                    previous=row['constraint']
                    observed_grasp[replay.size-1]=row['grasped']
                    observed_lift[replay.size-1]=row['lifted']
                    for key in first:
                        occurred=row['grasped'] and hit if key=='grasp_then_goal' else row[key]
                        if first[key] is None and occurred:
                            first[key]=replay.size
                            print(f'FIRST {key} {replay.size}',flush=True)
                    trace.append(row)
                    successes+=hit
                    obs=nxt
                metrics=episode_summary(trace)
                for key in STAGES:stage_totals[key]+=metrics['stages'][key]
                if use_her:
                    per_episode=to_episode(replay.data,start_idx,replay.size)
                    optimizer_buffer.store_episode(per_episode)
                    agent.update_normalizer(per_episode)
                    norm_rows.append(dict(step=replay.size,**sampler.last))
                    draw=sampler.records.pop()
                    draw[:,0]=index
                    norm_draws.append(draw)
                else:
                    part=slice(start_idx,replay.size)
                    o,g=agent._preproc_og(replay.data['obs'][part],replay.data['g'][part])
                    for norm,value in ((agent.o_norm,o),(agent.g_norm,g)):
                        norm.update(value)
                        norm.recompute_stats()
                if not warm:
                    for _ in range(cfg['updates_per_episode']):
                        loss=agent.update(optimizer_buffer,demo_buffer=None)
                        assert all(np.isfinite(x) for x in loss.values())
                        assert all(torch.isfinite(p).all().item() for p in agent.parameters())
                        updates+=1
                        carried={}
                        if use_her:
                            draw=sampler.records.pop()
                            optimization_draws.append(draw)
                            idx=(draw[:,0].astype(int)*horizon+draw[:,1])
                            assert (idx<replay.size).all()
                            virtual=(draw[:,2]>=0)&(draw[:,3]==0)
                            carried=dict(**sampler.last,virtual_zero_with_grasp=int((virtual&observed_grasp[idx]).sum()),
                                         virtual_zero_with_lift=int((virtual&observed_lift[idx]).sum()))
                            assert loss['bacth_reward']==float(draw[:,3].mean())
                        update_log.write(json.dumps(dict(step=replay.size,update=updates,**loss,**carried),allow_nan=False)+'\n')
                    assert all(int(s['step'])==updates for o in (agent.actor_optimizer,agent.critic_optimizer) for s in o.state.values())
                elapsed+=time.monotonic()-t0
                peak=max(peak,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                entry=dict(step=replay.size,episode=index+1,seed=episode_seed,initial=init,updates=updates,
                           cumulative_native_success=successes,training_seconds=elapsed,peak_rss_mib=peak,**metrics)
                episodes_log.write(json.dumps(entry,allow_nan=False)+'\n')
                physical_log.write(json.dumps(dict(initial=init,seed=episode_seed,trace=trace),allow_nan=False)+'\n')
                if replay.size%1000==0:
                    print(f'{group} step={replay.size} updates={updates} native_success_steps={successes} stage_episodes={stage_totals}',flush=True)
                if replay.size%cfg['checkpoint_interval']==0:
                    model=ckpts/f'step_{replay.size:06d}.pt'
                    save_checkpoint(model,agent,cfg,dims,probe,updates,replay.size)
                    with Path('.tmp/validation_slot.lock').open('a') as lock, (folder/f'validation_{replay.size:06d}.log').open('w') as output:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        subprocess.run([sys.executable,'-u','evaluate_pick.py','trained',
                                        f'evaluation/{group}_{replay.size:06d}.json','--model',str(model)],
                                       stdout=output,stderr=subprocess.STDOUT,check=True)
        np.savez_compressed(folder/'online_replay.npz',**{key:data[:replay.size] for key,data in replay.data.items()})
        if use_her:
            np.savez_compressed(folder/'her_draws.npz',normalization=np.stack(norm_draws),optimizer=np.stack(optimization_draws))
            dump(folder/'normalizer_draws.json',norm_rows)
        else:
            np.save(folder/'sample_indices.npy',np.stack(replay.samples))
        changes={k:int(torch.count_nonzero(parameter_vector(getattr(agent,k))-v)) for k,v in start.items()}
        assert all(changes.values())
        dump(folder/'summary.json',dict(group=group,seed=seed,initial_weights_sha256=init_hash,environment_steps=replay.size,
             actor_updates=updates,critic_updates=updates,first=first,native_success_steps=successes,training_stages=stage_totals,
             training_seconds=elapsed,wall_seconds=time.monotonic()-started,steps_per_second=replay.size/elapsed,
             peak_rss_mib=peak,parameter_changes=changes,env_recreated_after_activation=environments.recreated,
             config_sha256=digest(Path('configs/protocol.json')),dims=dims))
    finally:
        environments.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=['ddpg','her'])
    args=parser.parse_args()
    check_lock()
    cfg=json.loads(Path('configs/protocol.json').read_text())
    assert json.loads(Path('evaluation/2a_gate.json').read_text())['passed']
    folder=Path('logs')/args.group
    folder.mkdir()
    train(args.group,cfg,folder)


if __name__=='__main__':main()
