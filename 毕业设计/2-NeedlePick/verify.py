"""Reconcile training evidence independently of optimizer and render code."""
import gzip
import json
from pathlib import Path

from common import digest, np, torch
from her_replay import weights_digest
from summarize import verify_draws
from instrument import STAGES, episode_summary


def read(path):
    return json.loads(Path(path).read_text())


def read_lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def load_physics(group):
    with gzip.open(Path('logs')/group/'physical_trajectory.jsonl.gz','rt') as source:
        return [json.loads(line) for line in source]


def audit(cfg,group):
    log=Path('logs')/group
    ckpts=Path('checkpoints')/group
    summary=read(log/'summary.json')
    records=read_lines(log/'episodes.jsonl')
    updates=read_lines(log/'updates.jsonl')
    physical=load_physics(group)
    assert summary['config_sha256']==digest(Path('configs/protocol.json'))
    budget=cfg['train_budget']
    expected=(budget-cfg['warmup_steps'])//50*cfg['updates_per_episode']
    assert len(records)==len(physical)==budget//50
    assert len(updates)==summary['actor_updates']==summary['critic_updates']==expected
    assert summary['environment_steps']==budget
    assert [row['update'] for row in updates]==list(range(1,expected+1))
    assert all(np.isfinite(value) for row in updates for value in row.values())
    assert all(summary['parameter_changes'].values())
    std_paths=[ckpts/f'step_{step:06d}.pt' for step in range(0,budget+1,cfg['checkpoint_interval'])]
    for path in std_paths:
        model=torch.load(str(path),map_location='cpu',weights_only=True)
        step=int(path.stem.split('_')[-1])
        assert model['environment_steps']==step
        assert model['optimizer_updates']==max(0,(step-cfg['warmup_steps'])//50*cfg['updates_per_episode'])
        assert all(torch.isfinite(p).all().item() for p in model['model'].values())
        for n in model['normalizers'].values():
            assert torch.isfinite(n['mean']).all().item() and bool((n['std']>0).all()) and torch.isfinite(n['std']).all().item()
        if step==0:assert weights_digest(model['model'])==summary['initial_weights_sha256']
    trace=[r for episode in physical for r in episode['trace']]
    assert len(trace)==budget
    for rec,episode in zip(records,physical):
        assert rec['seed']==episode['seed']
        assert rec['initial']['signature']==episode['initial']['signature']
        assert all(rec[k]==v for k,v in episode_summary(episode['trace']).items())
    with np.load(log/'online_replay.npz',allow_pickle=False) as r:
        assert all(len(r[k])==budget and np.isfinite(r[k]).all() for k in r.files)
        raw={k:r[k] for k in ('r','g','ag_next')}
        hit=np.linalg.norm(raw['ag_next']-raw['g'],axis=1)<0.025
        assert np.array_equal(hit,[row['success'] for row in trace])
        assert np.array_equal(hit,r['native_success'][:,0])
        assert np.array_equal(hit.astype(int)-1,raw['r'][:,0])
        assert np.array_equal(r['actions'],[row['action'] for row in trace])
        assert np.array_equal(r['ag_next'],[row['waypoint_world'] for row in trace])
        assert np.array_equal(np.flatnonzero(r['dones']),np.arange(49,budget,50))
        assert np.array_equal(r['dones'],r['time_limit'])
        assert int(hit.sum())==summary['native_success_steps']
        for key,when in summary['first'].items():
            def occurred(row):
                return row['grasped'] and row['success'] if key=='grasp_then_goal' else row[key]
            assert next((i for i,row in enumerate(trace,1) if occurred(row)),None)==when
        assert summary['training_stages']=={k:sum(r['stages'][k] for r in records) for k in STAGES}
    if group=='her':
        with np.load(log/'her_draws.npz',allow_pickle=False) as idx:
            optimizer=idx['optimizer']
            norms=idx['normalization']
        assert optimizer.shape==(expected,cfg['batch_size'],5)
        assert norms.shape==(len(records),50,5)
        verify_draws(optimizer,np.array([u['step']//50 for u in updates]),raw,0.025)
        verify_draws(norms,np.arange(1,len(records)+1),raw,0.025)
        mask=optimizer[:,:,2]>=0
        zero=mask&(optimizer[:,:,3]==0)
        raw_index=optimizer[:,:,0].astype(int)*50+optimizer[:,:,1]
        grasped=np.array([row['grasped'] for row in trace])
        lifted=np.array([row['lifted'] for row in trace])
        assert np.array_equal(mask.sum(axis=1),[u['relabeled'] for u in updates])
        assert np.array_equal(zero.sum(axis=1),[u['relabeled_reward_zero'] for u in updates])
        assert np.array_equal((zero&grasped[raw_index]).sum(axis=1),
                              [u['virtual_zero_with_grasp'] for u in updates])
        assert np.array_equal((zero&lifted[raw_index]).sum(axis=1),
                              [u['virtual_zero_with_lift'] for u in updates])
        summary['sample_count']=int(mask.size)
        summary['relabeled']=int(mask.sum())
        summary['virtual_zero']=int(zero.sum())
        summary['virtual_zero_with_grasp']=int((zero&grasped[raw_index]).sum())
        summary['virtual_zero_with_lift']=int((zero&lifted[raw_index]).sum())
    else:
        indices=np.load(log/'sample_indices.npy',allow_pickle=False)
        assert indices.shape==(expected,cfg['batch_size'])
        assert indices.min()>=0 and np.all(indices<np.array([u['step'] for u in updates])[:,None])
        assert np.array_equal(raw['r'][indices,0].mean(axis=1),[u['bacth_reward'] for u in updates])
    summary.update(native_without_grasp=sum(r['native_without_grasp'] for r in records),
                   constraints_created=sum(r['constraints_created'] for r in records),
                   constraints_removed=sum(r['constraints_removed'] for r in records))
    return summary,records,physical


def compare_group_protocol(config,ddpg,her):
    budget=config['warmup_steps']
    assert ddpg[0]['initial_weights_sha256']==her[0]['initial_weights_sha256']
    assert [r['seed'] for r in ddpg[1]]==[r['seed'] for r in her[1]]
    assert [r['initial']['signature'] for r in ddpg[1]]==[r['initial']['signature'] for r in her[1]]
    with np.load('logs/ddpg/online_replay.npz') as a,np.load('logs/her/online_replay.npz') as b:
        assert a.files==b.files
        assert all(np.array_equal(a[k][:budget],b[k][:budget]) for k in a.files), 'warm-up trajectories differ'


def audit_evaluation(config,result,initial_signature,group,step):
    assert result['trials']==30 and result['unique_layouts']==1
    assert [r['seed'] for r in result['rows']]==config['validation_seeds']
    assert result['checkpoint_sha256']==digest(Path('checkpoints')/group/f'step_{step:06d}.pt')
    for row in result['rows']:
        assert row['layout']['signature']==initial_signature
        trace=row['trace']
        assert len(trace)==50
        for rec in trace:
            assert rec['success']==(rec['goal_mm']<5)
            assert rec['reward']==int(rec['success'])-1
        assert all(row[k]==v for k,v in episode_summary(trace).items())
