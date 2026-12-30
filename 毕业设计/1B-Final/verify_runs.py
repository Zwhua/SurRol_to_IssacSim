"""Audit retained online trajectories, optimizer batches, and validation."""
import math
from pathlib import Path

from common import digest, np, torch
from evaluate_final import CONFIG, read
from her_replay import weights_digest
from summarize import read_jsonl, verify_draws


def verify_training(cfg, member):
    path=Path(f'logs/seed_{member}')
    ckpt=Path(f'checkpoints/seed_{member}')
    summary=read(path/'summary.json')
    episodes=read_jsonl(path/'episodes.jsonl')
    updates=read_jsonl(path/'updates.jsonl')
    norms=read(path/'normalizer_draws.json')
    n=cfg['train_budget']
    budget_updates=((n-cfg['warmup_steps'])//50)*cfg['updates_per_episode']
    assert summary['seed']==member and summary['protocol_sha256']==digest(CONFIG)
    assert len(episodes)==len(norms)==n//50
    assert len(updates)==summary['actor_updates']==summary['critic_updates']==budget_updates
    assert [row['update'] for row in updates]==list(range(1,budget_updates+1))
    assert [row['step'] for row in episodes]==list(range(50,n+1,50))
    assert [row['seed'] for row in episodes]==list(range(member*10000,member*10000+n//50))
    assert all(math.isfinite(value) for row in updates for value in row.values())
    threshold=read(path/'task.json')['distance_threshold_bullet_units']
    with np.load(path/'online_replay.npz',allow_pickle=False) as raw:
        assert all(len(raw[k])==n and np.isfinite(raw[k]).all() for k in raw.files)
        expected=(np.linalg.norm(raw['ag_next']-raw['g'],axis=-1)<threshold)
        assert np.array_equal(expected,raw['native_success'].ravel().astype(bool))
        assert np.array_equal(raw['r'].ravel(),expected.astype(int)-1)
        hits=np.flatnonzero(expected)
        assert len(hits)==summary['success_transitions']
        assert (int(hits[0])+1 if len(hits) else None)==summary['first_success_reward_step']
        assert np.array_equal(np.flatnonzero(raw['dones']),np.arange(49,n,50))
        assert np.array_equal(raw['dones'],raw['time_limit'])
        assert np.array_equal(expected.reshape(-1,50)[:,-1],[r['final_success'] for r in episodes])
        assert np.array_equal(expected.reshape(-1,50).any(axis=1),[r['ever_success'] for r in episodes])
        assert np.array_equal(raw['r'].reshape(-1,50).sum(axis=1),[r['episode_return'] for r in episodes])
        trajectory={key:raw[key] for key in ('r','g','ag_next')}

    with np.load(path/'her_draws.npz',allow_pickle=False) as draws:
        opt=draws['optimizer']
        normal=draws['normalization']
        assert opt.shape==(budget_updates,cfg['batch_size'],5) and normal.shape==(len(episodes),50,5)
        verify_draws(opt,np.array([r['step']//50 for r in updates]),trajectory,threshold)
        verify_draws(normal,np.arange(1,len(episodes)+1),trajectory,threshold)
        assert np.all(normal[:,:,0]==np.arange(len(episodes))[:,None])
        for array, logs in ((opt,updates),(normal,norms)):
            mask=array[:,:,2]>=0
            assert np.array_equal(mask.sum(axis=1),[r['relabeled'] for r in logs])
            assert np.array_equal((mask & (array[:,:,3]==0)).sum(axis=1),[r['relabeled_reward_zero'] for r in logs])
        mask=opt[:,:,2]>=0
        summary.update(optimization_draws=int(mask.size),
                       relabeled_draws=int(mask.sum()),relabeled_zero=int((mask & (opt[:,:,3]==0)).sum()),
                       episodes_any=int(sum(r['ever_success'] for r in episodes)),
                       episodes_final=int(sum(r['final_success'] for r in episodes)))

    initial=torch.load(str(ckpt/'step_000000.pt'),weights_only=True,map_location='cpu')
    assert summary['initial_weights_sha256']==weights_digest(initial['model'])
    for step in range(cfg['checkpoint_interval'],n+1,cfg['checkpoint_interval']):
        file=ckpt/f'step_{step:06d}.pt'
        model=torch.load(str(file),weights_only=True,map_location='cpu')
        assert model['environment_steps']==step
        assert model['optimizer_updates']==((step-cfg['warmup_steps'])//50)*cfg['updates_per_episode']
        assert all(torch.isfinite(t).all().item() for t in model['model'].values())
        for norms in model['normalizers'].values():
            assert all(torch.isfinite(t).all().item() for t in norms.values()) and (norms['std']>0).all().item()
    final=model
    for key in ('actor','critic'):
        numbers=sum(int(torch.count_nonzero(val!=initial['model'][name]))
                    for name,val in final['model'].items() if name.startswith(key+'.'))
        assert numbers==summary['parameter_changes'][key] and numbers>0
    summary['verified']=True
    return summary, episodes


def verify_test(data, cfg, gate, model=None):
    rows=data['rows']
    assert data['split']=='test' and data['trials']==len(rows)==100 and data['unique_layouts']==100
    assert data['evaluation_env_steps']==5000
    assert [r['seed'] for r in rows]==cfg['test_seeds']
    assert data['checkpoint_sha256']==(model['sha256'] if model else None)
    assert data['network_and_norm_frozen']==bool(model)
    for r in rows:
        trace=r['trace']
        assert r['layout']['signature']==gate['layouts'][str(r['seed'])]['signature']
        assert len(trace)==r['steps']==50
        rewards=np.array([s['reward'] for s in trace])
        hit=np.array([s['success'] for s in trace])
        errors=np.array([s['error_mm'] for s in trace])
        tips=np.array([s['tip_world'] for s in trace])
        assert np.isfinite(tips).all()
        expected=np.linalg.norm(tips-np.asarray(r['layout']['desired_goal']),axis=1)*200
        np.testing.assert_allclose(errors,expected,rtol=0,atol=1e-10)
        assert np.array_equal(hit,errors<5) and np.array_equal(rewards,hit.astype(int)-1)
        assert hit[-1]==r['final_success'] and hit.any()==r['ever_success'] and hit[-5:].all()==r['hold_last5']
        assert r['first_success_step']==(int(np.flatnonzero(hit)[0])+1 if hit.any() else None)
        assert errors.min()==r['min_error_mm'] and errors[-1]==r['final_error_mm']
        assert rewards.sum()==r['episode_return']
    for key in ('ever_success','final_success','hold_last5'):
        assert data[key]==sum(r[key] for r in rows)
