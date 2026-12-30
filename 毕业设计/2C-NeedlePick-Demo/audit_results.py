"""Check stored trajectories, sample provenance, optimizers and frozen policy evaluations."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

from common import digest,np,torch
from her_replay import weights_digest
from instrument import episode_summary
from summarize import verify_draws


def read(path):return json.loads(Path(path).read_text())


def lines(path):
    with Path(path).open() as f:return [json.loads(x) for x in f]


def data_and_audit(cfg):
    manifest=read('demonstrations/manifest.json')
    assert manifest['config_sha256']==digest(Path('configs/protocol.json'))
    for p,h in manifest['files'].items():assert digest(Path(p))==h
    rows=read('demonstrations/physical_trajectories.json')['rows']
    assert len(rows)==30 and all(r['stages']['stable'] for r in rows)
    assert [r['seed'] for r in rows]==cfg['demo_seeds']
    with np.load('demonstrations/oracle_numeric_transitions.npz',allow_pickle=False) as data:
        assert data['observation'].shape==(30,51,19) and data['actions'].shape==(30,50,5)
        raw=dict(ag_next=data['achieved_goal'][:,1:].reshape(-1,3),g=data['desired_goal'][:,1:].reshape(-1,3),
                 r=data['native_reward'].reshape(-1,1))
        for i,row in enumerate(rows):
            computed=episode_summary(row['trace'])
            assert all(row[k]==v for k,v in computed.items())
            assert row['trace_sha256']==sha256(json.dumps([row['layout'],row['trace']],sort_keys=True).encode()).hexdigest()
            assert row['action_sha256']==sha256(np.asarray(data['actions'][i],dtype='<f8').tobytes()).hexdigest()
            assert np.array_equal(data['actions'][i],[r['action'] for r in row['trace']])
            assert np.array_equal(data['achieved_goal'][i,1:],[r['waypoint_world'] for r in row['trace']])
            assert np.array_equal(data['native_success'][i],[r['success'] for r in row['trace']])
    assert np.array_equal(raw['r'][:,0],(np.linalg.norm(raw['ag_next']-raw['g'],axis=1)<.025).astype(int)-1)
    return manifest,rows,raw


def check_val(group,step,cfg,signature,initial=False):
    model=Path('checkpoints')/group/f'step_{step:06d}.pt'
    value=read(f'evaluation/{group}_{step:06d}.json')
    assert value['trials']==30 and value['unique_layouts']==1
    assert value['checkpoint_sha256']==digest(model)
    assert value['policy']==('initial' if initial else 'trained')
    assert [r['seed'] for r in value['rows']]==cfg['validation_seeds']
    for row in value['rows']:
        assert row['layout']['signature']==signature
        assert all(row[k]==v for k,v in episode_summary(row['trace']).items())
        for r in row['trace']:assert r['success']==(r['goal_mm']<5) and r['reward']==int(r['success'])-1
    mdl=torch.load(str(model),map_location='cpu',weights_only=True)
    assert all(torch.isfinite(t).all().item() for t in mdl['model'].values())
    for v in mdl['normalizers'].values():
        assert all(torch.isfinite(t).all().item() for t in v.values()) and bool((v['std']>0).all())
    return value


def audit(cfg,demos):
    summaries={group:read(f'logs/{group}/summary.json') for group in ('bc','ddpgbc')}
    bc,rl=summaries['bc'],summaries['ddpgbc']
    assert bc['online_steps']==0 and rl['online_steps']==20000
    assert bc['initial_weights_sha256']==rl['initial_weights_sha256']
    original={}
    for group in summaries:
        ckpt=torch.load(f'checkpoints/{group}/step_000000.pt',map_location='cpu',weights_only=True)
        assert weights_digest(ckpt['model'])==summaries[group]['initial_weights_sha256']
        original[group]=ckpt
        assert summaries[group]['config_sha256']==digest(Path('configs/protocol.json'))
    for kind,key_values in original['bc']['normalizers'].items():
        for key,v in key_values.items():assert torch.equal(v,original['ddpgbc']['normalizers'][kind][key])
    for group in summaries:
        filled=np.load(f'logs/{group}/prefill_normalizer_draws.npy',allow_pickle=False).copy()
        assert np.all(filled[:,:,0]==0)
        filled[:,:,0]=np.arange(30)[:,None]
        verify_draws(filled,np.arange(1,31),demos,.025)
    bcu=lines('logs/bc/updates.jsonl')
    rlu=lines('logs/ddpgbc/updates.jsonl')
    assert len(bcu)==bc['cycles']==cfg['bc_updates']
    assert len(rlu)==rl['cycles']==15200 and rl['counts']['rl_actor']==rl['counts']['critic']==30400
    assert rl['counts']['bc_actor']==15200 and bc['counts']['critic']==bc['counts']['rl_actor']==0
    for group,step in [('bc',cfg['bc_updates']),('ddpgbc',cfg['train_budget'])]:
        last=torch.load(f'checkpoints/{group}/step_{step:06d}.pt',map_location='cpu',weights_only=True)
        for label in ('actor','critic'):
            n=sum(int(torch.count_nonzero(v!=original[group]['model'][k])) for k,v in last['model'].items() if k.startswith(label+'.'))
            assert n==summaries[group][label+'_changed_parameters'] and (n>0)==(label=='actor' or group=='ddpgbc')
    assert all(np.isfinite(val) for seq in (bcu,rlu) for row in seq for val in row.values())
    probes=[row for row in rlu if 'rl_parameter_gradient_l2' in row]
    assert probes and any(row['online_actor_delta_l2']>0 and row['rl_parameter_gradient_l2']>0 for row in probes)
    assert any(r['rl_parameter_gradient_l2']>0 for r in probes)
    rl['nonzero_rl_gradient_probes']=sum(r['rl_parameter_gradient_l2']>0 for r in probes)
    rl['rl_gradient_probes']=len(probes)
    rl['first_rl_probe']=probes[0]
    assert sum(r['bc_active'] for r in rlu)==rl['counts']['bc_effective']
    with np.load('logs/ddpgbc/online_replay.npz',allow_pickle=False) as r:
        assert len(r['r'])==20000 and all(np.isfinite(r[k]).all() for k in r.files)
        hold={k:r[k] for k in ('r','g','ag_next')}
        all_raw={k:np.concatenate((demos[k],hold[k])) for k in demos}
        hit=np.linalg.norm(r['ag_next']-r['g'],axis=1)<.025
        assert np.array_equal(hit,r['native_success'][:,0])
        assert int(hit.sum())==rl['native_success_steps']
        assert np.array_equal(np.flatnonzero(r['dones']),np.arange(49,20000,50))
        assert np.array_equal(r['r'][:,0],hit.astype(int)-1)
        with gzip.open('logs/ddpgbc/physical.jsonl.gz','rt') as file:
            physics=[json.loads(s) for s in file]
        assert len(physics)==400 and all(len(s['trace'])==50 for s in physics)
        observed=[x for episode in physics for x in episode['trace']]
        assert np.array_equal(hit,[r['success'] for r in observed])
        assert np.array_equal(r['actions'],[x['action'] for x in observed])
        assert np.array_equal(r['ag_next'],[x['waypoint_world'] for x in observed])
        for key in ('grasped','lifted','success'):
            assert next((i for i,row in enumerate(observed,1) if row[key]),None)==rl['first'].get(key)
    with np.load('logs/bc/optimization_draws.npz') as d:
        samples=d['draws']
        verify_draws(samples,np.full(len(bcu),30),demos,.025)
    bc['her_relabeled']=int((samples[:,:,2]>=0).sum())
    with np.load('logs/ddpgbc/optimization_draws.npz') as d:
        s=d['draws']
        mixed,expert=s[:,0],s[:,1]
        assert mixed.shape==expert.shape==(15200,128,5)
        verify_draws(mixed,np.array([r['step']//50+30 for r in rlu]),all_raw,.025)
        verify_draws(expert,np.full(len(rlu),30),demos,.025)
        assert np.array_equal((mixed[:,:,0]<30).sum(axis=1),[r['mixed_prefill_draws'] for r in rlu])
        for tag,arr in [('mixed',mixed),('demo',expert)]:
            assert np.array_equal((arr[:,:,2]>=0).sum(axis=1),[r[tag+'_relabeled'] for r in rlu])
        rl['mixed_prefill_draws']=int((mixed[:,:,0]<30).sum())
        rl['mixed_online_draws']=int((mixed[:,:,0]>=30).sum())
        rl['dedicated_demo_draws']=int(expert.shape[0]*expert.shape[1])
        rl['mixed_her_relabeled']=int((mixed[:,:,2]>=0).sum())
        rl['dedicated_her_relabeled']=int((expert[:,:,2]>=0).sum())
    norms=np.load('logs/ddpgbc/online_normalizer_draws.npy',allow_pickle=False)
    assert norms.shape==(400,50,5) and np.all(norms[:,:,0]==(np.arange(400)+30)[:,None])
    verify_draws(norms,np.arange(31,431),all_raw,.025)
    return summaries,bcu,rlu,physics
