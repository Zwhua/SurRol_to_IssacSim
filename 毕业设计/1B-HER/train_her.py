"""Matched DDPG+HER experiment with audited online interactions."""
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

from common import (DDPG, bullet, digest, dimensions, dump, environment_facts, forbid_oracle,
                    gym, initialize, np, parameter_vector, reset, save_checkpoint, torch)
from train import OnlineReplay
from evaluate import layout
from her_replay import AuditedSampler, repository_buffer, to_episode, weights_digest


def training(seed, cfg, protocol_hash, out):
    initialize(seed,cfg['torch_threads'])
    env=gym.make(cfg['env'])
    peak=0; elapsed_train=0; first_hit=None; update_count=0; t0=time.monotonic()
    try:
        assert bullet.getConnectionInfo()['connectionMethod']==bullet.DIRECT
        forbid_oracle(env);env.action_space.seed(seed+1)
        probe=reset(env,seed); dims=dimensions(env,probe); horizon=env.spec.max_episode_steps
        assert horizon==50 and cfg['diagnostic_steps'] % horizon==0
        her_cfg=cfg['experiment_her']
        sampler=AuditedSampler(env,her_cfg,seed+her_cfg['sampler_seed_offset'])
        buffer=repository_buffer(dims,cfg,sampler)
        agent=DDPG(dict(dims,act_rand_sampler=env.action_space.sample),sampler,
                   SimpleNamespace(**cfg['agent']))
        assert agent.update_epoch==1 and sampler.sampler.future_p==0.8
        reference=torch.load('../1B/checkpoints/seed_71251/step_000000.pt',map_location='cpu',weights_only=True)
        init_hash=weights_digest(agent.state_dict())
        assert init_hash==weights_digest(reference['model'])
        for key, norm in (('observation',agent.o_norm),('goal',agent.g_norm)):
            for stat in ('mean','std'):
                np.testing.assert_array_equal(getattr(norm,stat),reference['normalizers'][key][stat].numpy())
        np.testing.assert_array_equal(agent.get_action(probe,noise=False),reference['probe_action'].numpy())
        dump(out/'initial_weight_check.json',dict(her_sha256=init_hash,pure_ddpg_sha256=weights_digest(reference['model']),
             matching_tensors=len(reference['model']),matching_normalizers=True,matching_initial_probe_action=True))
        del reference
        initial={name:parameter_vector(getattr(agent,name)) for name in ('actor','critic')}
        replay=OnlineReplay(cfg['diagnostic_steps'],dims,cfg['batch_size'],seed+2)
        ckpts=Path('checkpoints')/out.name; ckpts.mkdir();dump(out/'task.json',environment_facts(env,dims))
        save_checkpoint(ckpts/'step_000000.pt',agent,cfg,dims,probe,0,0)
        episodes=cfg['diagnostic_steps']//horizon
        normaudit=[]
        with np.load('../1B/logs/seed_71251/online_replay.npz',allow_pickle=False) as previous:
            warm_reference={key:previous[key][:cfg['warmup_steps']] for key in previous.files}
        with (out/'episodes.jsonl').open('w',buffering=1) as ep_file,(out/'updates.jsonl').open('w',buffering=1) as up_file:
            for ep in range(episodes):
                start=time.monotonic();low=replay.size
                epseed=seed*10000+ep
                obs=reset(env,epseed); scene=layout(env,obs);scale=1000/env.unwrapped.SCALING
                start_error=float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal'])*scale)
                warm=low<cfg['warmup_steps'];noise_count=clip_count=0;min_error=float('inf')
                for step in range(1,horizon+1):
                    raw=None if warm else agent.get_action(obs,noise=False)
                    if warm:action=env.action_space.sample()
                    else:
                        state=np.random.get_state(); action=agent.get_action(obs,noise=True); end_state=np.random.get_state()
                        np.random.set_state(state)
                        noise=agent.max_action*agent.noise_eps*np.random.randn(dims['act'])
                        np.random.set_state(end_state)
                        preclip=raw+noise
                        np.testing.assert_allclose(action,preclip.clip(-agent.max_action,agent.max_action),rtol=0,atol=1e-7)
                        clip_count+=int(np.count_nonzero(np.abs(preclip)>agent.max_action));noise_count+=1
                    nxt,reward,done,info=env.step(action.copy());hit=bool(info['is_success']);truncated=bool(info.get('TimeLimit.truncated'))
                    assert float(reward)==int(hit)-1
                    np.testing.assert_array_equal(nxt['desired_goal'],obs['desired_goal'])
                    replay.add(obs,action,float(reward),nxt,hit,done,truncated,epseed,step,raw)
                    if hit and first_hit is None:first_hit=replay.size; print('FIRST_SUCCESS_REWARD',first_hit,flush=True)
                    final_error=float(np.linalg.norm(nxt['achieved_goal']-nxt['desired_goal'])*scale)
                    min_error=min(min_error,final_error); obs=nxt
                assert done and truncated
                rows=slice(low,replay.size)
                if warm:
                    for key, expected in warm_reference.items():
                        np.testing.assert_array_equal(replay.data[key][rows],expected[rows])
                episode_batch=to_episode(replay.data,low,replay.size)
                buffer.store_episode(episode_batch)
                assert buffer.n_transitions_stored==replay.size
                agent.update_normalizer(episode_batch)
                assert len(sampler.records)==ep+update_count+1
                normaudit.append(dict(episode=ep+1, step=replay.size, **sampler.last))
                sampler.records[-1][:,0]=ep  # Normalizer draws exclusively from the latest episode.
                if not warm:
                    for _ in range(cfg['updates_per_episode']):
                        metrics=agent.update(buffer,demo_buffer=None)
                        assert all(np.isfinite(x) for x in metrics.values())
                        assert all(torch.isfinite(p).all().item() for p in agent.parameters())
                        batch=sampler.last
                        expected_reward=(batch['relabeled_reward_zero']+batch['unrelabeled_reward_zero'])/batch['batch_size']-1
                        assert metrics['bacth_reward']==expected_reward
                        update_count+=1
                        up_file.write(json.dumps(dict(metrics,update=update_count,step=replay.size,**batch),allow_nan=False)+'\n')
                    assert all(int(state['step'])==update_count for optimizer in
                               (agent.actor_optimizer,agent.critic_optimizer) for state in optimizer.state.values())
                elapsed_train+=time.monotonic()-start; peak=max(peak,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                successes=int(replay.data['native_success'][:replay.size].sum())
                ep_row=dict(episode=ep+1,seed=epseed,step=replay.size,initial=scene,initial_mm=start_error,
                       min_mm=min_error,final_mm=final_error,ever_success=bool(replay.data['native_success'][rows].any()),
                       final_success=hit,episode_return=float(replay.data['r'][rows].sum()),first_success_reward_step=first_hit,
                       buffer_success_count=successes,buffer_success_ratio=successes/replay.size,updates=update_count,
                       mean_absolute_action=float(np.abs(replay.data['actions'][rows]).mean()),
                       mean_absolute_noise_after_clipping=float(np.abs(replay.data['exploration_delta'][rows]).mean()),
                       clipped_actor_component_fraction=clip_count/(noise_count*dims['act']) if noise_count else None,
                       training_seconds=elapsed_train,peak_rss_mib=peak)
                ep_file.write(json.dumps(ep_row,allow_nan=False)+'\n')
                if replay.size%1000==0:print({k:v for k,v in ep_row.items() if k!='initial'},flush=True)
                if replay.size%cfg['checkpoint_interval']==0:
                    model=ckpts/f'step_{replay.size:06d}.pt'
                    save_checkpoint(model,agent,cfg,dims,probe,update_count,replay.size)
                    val_file=Path('evaluation')/f'{out.name}_step_{replay.size:06d}.json'
                    with (out/f'validation_{replay.size:06d}.log').open('w') as log:
                        subprocess.run([sys.executable,'-u','evaluate_her.py',str(val_file),'--model',str(model)],stdout=log,stderr=subprocess.STDOUT,check=True)
        changes={n:int(torch.count_nonzero(parameter_vector(getattr(agent,n))-x)) for n,x in initial.items()}
        assert all(changes.values())
        replay.save(out)
        norm_records=np.stack([record for record in sampler.records if len(record)==50])
        update_records=np.stack([record for record in sampler.records if len(record)==cfg['batch_size']])
        assert len(norm_records)==episodes and len(update_records)==update_count
        np.savez_compressed(out/'her_draws.npz',normalization=norm_records,optimizer=update_records,
                            columns=['episode_index','action_index','future_state_index_or_minus_one',
                                     'training_reward','original_goal_reward'])
        dump(out/'normalizer_draws.json',normaudit)
        assert np.array_equal(replay.data['native_success'][:replay.size]-1,replay.data['r'][:replay.size])
        dump(out/'summary.json',dict(seed=seed,protocol_sha256=protocol_hash,environment_steps=replay.size,
           actor_updates=update_count,critic_updates=update_count,first_success_reward_step=first_hit,success_transitions=successes,
           parameter_changes=changes,initial_weights_sha256=init_hash,warmup_identical_steps=cfg['warmup_steps'],training_seconds=elapsed_train,wall_seconds=time.monotonic()-t0,
           training_steps_per_second=replay.size/elapsed_train,peak_rss_mib=peak))
    finally:env.close()

if __name__=='__main__':
    conf=Path('EXPERIMENT_CONFIG.json')
    cfg=json.loads(conf.read_text())
    seed,=cfg['train_seeds']
    lock=json.loads(Path('locked_sha256.json').read_text())
    assert all(digest(Path(path))==expected for path,expected in lock.items())
    pure=json.loads(Path('../1B/configs/protocol.json').read_text())
    assert all(cfg[k]==pure[k] for k in pure if k not in {'stage','train_seeds'})
    preflight=json.loads(Path('logs/preflight/audit.json').read_text())
    assert preflight['passed'] and preflight['protocol_sha256']==digest(conf)
    out=Path('logs')/f'seed_{seed}'
    out.mkdir()
    training(seed,cfg,digest(conf),out)
