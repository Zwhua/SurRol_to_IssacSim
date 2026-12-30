"""Verify the actual online samples, both HER pools and their optimization traces."""
from collections import Counter
import gzip
import json
from pathlib import Path
import math

from common import digest,np,torch
from her_replay import weights_digest
from instrument import STAGES,episode_summary
from summarize import verify_draws

CONFIG=Path('configs/protocol.json')


def read(p):
    return json.loads(Path(p).read_text())


def lines(p):
    with Path(p).open() as stream:
        return [json.loads(line) for line in stream]


def checkpoint_info(path,step,seed):
    ckpt=torch.load(str(path),map_location='cpu',weights_only=True)
    assert ckpt['environment_steps']==step
    assert ckpt['optimizer_updates']==max(0,(step-1000)//50*40)
    assert json.loads(ckpt['dimensions_json'])=={'obs':19,'goal':3,'act':5,'max_action':1.0}
    assert json.loads(ckpt['config_json'])==read(CONFIG)
    assert all(torch.isfinite(tensor).all().item() for tensor in ckpt['model'].values())
    for n in ckpt['normalizers'].values():
        assert all(torch.isfinite(v).all().item() for v in n.values())
        assert (n['std']>0).all().item()
    info=dict(path=str(path),sha256=digest(path),weights_sha256=weights_digest(ckpt['model']),step=step,
              seed=seed,normalizers={k:{name:v.tolist() for name,v in n.items()} for k,n in ckpt['normalizers'].items()})
    return info,ckpt


def demo():
    manifest=read('demonstrations/manifest.json')
    assert manifest['episodes']==manifest['full_success']==30 and manifest['transitions']==1500
    for name,h in manifest['files'].items():assert digest(Path(name))==h
    with np.load('demonstrations/oracle_numeric_transitions.npz',allow_pickle=False) as n:
        return dict(ag_next=n['achieved_goal'][:,1:].reshape(-1,3),g=n['desired_goal'][:,1:].reshape(-1,3),r=n['native_reward'].reshape(-1,1))


def verify(seed,cfg,demos):
    stem=Path(f'logs/seed_{seed}')
    folder=Path(f'checkpoints/seed_{seed}')
    s=read(stem/'summary.json')
    assert s['seed']==seed and s['online_steps']==20000 and s['cycles']==15200
    assert s['config_sha256']==digest(CONFIG)
    ep=lines(stem/'episodes.jsonl')
    updates=lines(stem/'updates.jsonl')
    assert len(ep)==400 and len(updates)==15200
    assert [r['update'] for r in updates]==list(range(1,15201))
    assert all(math.isfinite(v) for row in updates for v in row.values())
    assert [r['seed'] for r in ep]==list(range(seed*10000,seed*10000+400))
    assert [r['step'] for r in ep]==list(range(50,20001,50))
    assert s['counts']['rl_actor']==s['counts']['critic']==30400 and s['counts']['bc_actor']==15200
    assert sum(r['bc_active'] for r in updates)==s['counts']['bc_effective']
    probes=[r for r in updates if 'rl_parameter_gradient_l2' in r]
    good=sum(r['rl_parameter_gradient_l2']>0 and r['online_actor_delta_l2']>0 for r in probes)
    assert good>0
    n=np.load(stem/'prefill_normalizer_draws.npy',allow_pickle=False)
    assert n.shape==(30,50,5) and np.all(n[:,:,0]==0)
    n[:,:,0]=np.arange(30)[:,None]
    verify_draws(n,np.arange(1,31),demos,.025)

    with gzip.open(stem/'physical.jsonl.gz','rt') as f:
        physical=[json.loads(line) for line in f]
    assert len(physical)==len(ep)
    for row,source in zip(ep,physical):
        assert row['seed']==source['seed'] and row['initial']==source['initial']
        assert len(source['trace'])==50 and all(row[k]==v for k,v in episode_summary(source['trace']).items())
    trace=[pt for row in physical for pt in row['trace']]
    assert s['stages']=={key:sum(r['stages'][key] for r in ep) for key in STAGES}
    assert all(s['first'].get(key)==next((i for i,r in enumerate(trace,1) if r[key]),None)
               for key in ('approach','aligned','grasped','lifted','success'))
    with np.load(stem/'online_replay.npz',allow_pickle=False) as buf:
        assert all(len(buf[k])==20000 and np.isfinite(buf[k]).all() for k in buf.files)
        hit=np.linalg.norm(buf['ag_next']-buf['g'],axis=1)<.025
        assert np.array_equal(hit,buf['native_success'][:,0])
        assert np.array_equal(hit,[d['success'] for d in trace])
        assert np.array_equal(buf['r'][:,0],hit.astype(int)-1)
        assert np.array_equal(buf['actions'],[d['action'] for d in trace])
        assert np.array_equal(buf['ag_next'],[d['waypoint_world'] for d in trace])
        assert np.array_equal(np.flatnonzero(buf['dones']),np.arange(49,20000,50))
        assert np.array_equal(buf['dones'],buf['time_limit'])
        assert s['native_success_steps']==int(hit.sum())
        all_raw={k:np.concatenate((demos[k],buf[k])) for k in demos}
    norms=np.load(stem/'online_normalizer_draws.npy',allow_pickle=False)
    assert norms.shape==(400,50,5) and np.all(norms[:,:,0]==np.arange(30,430)[:,None])
    verify_draws(norms,np.arange(31,431),all_raw,.025)
    with np.load(stem/'optimization_draws.npz',allow_pickle=False) as draws:
        assert draws['draws'].shape==(15200,2,128,5)
        mixed,expert=draws['draws'].transpose(1,0,2,3)
    verify_draws(mixed,np.array([r['step']//50+30 for r in updates]),all_raw,.025)
    verify_draws(expert,np.full(15200,30),demos,.025)
    for label,data in (('mixed',mixed),('demo',expert)):
        mask=data[:,:,2]>=0
        assert np.array_equal(mask.sum(axis=1),[r[label+'_relabeled'] for r in updates])
        assert np.array_equal((mask&(data[:,:,3]==0)).sum(axis=1),[r[label+'_her_zero'] for r in updates])
    assert np.array_equal((mixed[:,:,0]<30).sum(axis=1),[r['mixed_prefill_draws'] for r in updates])

    initial,start=checkpoint_info(folder/'step_000000.pt',0,seed)
    assert initial['weights_sha256']==s['initial_weights_sha256']
    validation={}
    demo_signature=read('demonstrations/physical_trajectories.json')['rows'][0]['layout']['signature']
    assert {r['initial']['signature'] for r in ep}=={demo_signature}
    for step in range(5000,20001,5000):
        final,ckpt=checkpoint_info(folder/f'step_{step:06d}.pt',step,seed)
        v=read(f'evaluation/seed_{seed}_{step:06d}.json')
        assert v['checkpoint_sha256']==final['sha256'] and v['unique_layouts']==1
        assert [r['seed'] for r in v['rows']]==cfg['validation_seeds']
        assert {r['layout']['signature'] for r in v['rows']}=={demo_signature}
        validation[str(step)]={k:value for k,value in v.items() if k!='rows'}
    for label in ('actor','critic'):
        delta=sum(int(torch.count_nonzero(v!=start['model'][k])) for k,v in ckpt['model'].items() if k.startswith(label+'.'))
        assert delta==s[label+'_changed_parameters'] and delta>0
    s.update(rl_grad_checks=len(probes),rl_nonzero_gradient_and_adam_checks=good,first_rl_probe=probes[0],
             mixed_online_draws=int((mixed[:,:,0]>=30).sum()),mixed_demo_draws=int((mixed[:,:,0]<30).sum()),
             dedicated_demo_draws=int(expert.shape[0]*expert.shape[1]),validation=validation,
             native_endpoint_episodes=sum(r['final_native'] for r in ep),signatures=[demo_signature])
    return s,initial,final
