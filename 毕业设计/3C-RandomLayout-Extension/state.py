"""Verify the deterministic 3B prefix and archive complete learning state."""
from itertools import islice
from pathlib import Path
import gzip
import json
import random

from common import digest, dump, np, torch
from her_replay import weights_digest

OLD=Path('../3B-RandomLayout-DDPGBC')
REF=OLD/'logs/seed_73501'


def check_model(path, point):
    archived=torch.load(str(OLD/'checkpoints/seed_73501'/path.name),map_location='cpu',weights_only=True)
    current=torch.load(str(path),map_location='cpu',weights_only=True)
    assert current['environment_steps']==archived['environment_steps']==point
    assert current['optimizer_updates']==archived['optimizer_updates']
    assert current['dimensions_json']==archived['dimensions_json']
    assert current['model'].keys()==archived['model'].keys()
    for key,tensor in current['model'].items():
        assert torch.equal(tensor,archived['model'][key]),(point,key)
    for key,stats in current['normalizers'].items():
        for name,tensor in stats.items():
            assert torch.equal(tensor,archived['normalizers'][key][name]),(point,key,name)
    for key,tensor in current['probe'].items():
        assert torch.equal(tensor,archived['probe'][key]),(point,key)
    assert torch.equal(current['probe_action'],archived['probe_action']),point
    return weights_digest(current['model'])


def prefix(out,replay,optimization,norms,models):
    assert replay.size==20000 and len(optimization)==15200 and len(norms)==400
    assert set(models)=={0,5000,10000,15000,20000}
    for filename,n in [('episodes.jsonl',400),('updates.jsonl',15200)]:
        with (out/filename).open() as actual,(REF/filename).open() as archived:
            a,b=list(islice(actual,n)),list(archived)
        assert len(a)==n and a==b,filename
    with gzip.open(out/'physical.jsonl.gz','rt') as actual,gzip.open(REF/'physical.jsonl.gz','rt') as archived:
        for i,(a,b) in enumerate(zip(islice(actual,400),archived),1):
            assert a==b,('physical',i)
        assert i==400
    with np.load(REF/'online_replay.npz',allow_pickle=False) as archived:
        assert set(archived.files)==set(replay.data)
        for k in archived.files:
            np.testing.assert_array_equal(replay.data[k][:20000],archived[k],err_msg=k)
    with np.load(REF/'optimization_draws.npz',allow_pickle=False) as archived:
        np.testing.assert_array_equal(np.stack(optimization),archived['draws'])
    for name,actual in [('online_normalizer_draws.npy',np.stack(norms)),
                        ('prefill_normalizer_draws.npy',np.load(out/'prefill_normalizer_draws.npy',allow_pickle=False))]:
        np.testing.assert_array_equal(actual,np.load(REF/name,allow_pickle=False))
    p=Path('evaluation/seed_73501_020000.json')
    a=json.loads(p.read_text())
    b=json.loads((OLD/p).read_text())
    assert a['rows']==b['rows'] and all(a[k]==b[k] for k in
           ('trials','unique_layouts','stage_counts','final_native','median_final_mm'))
    dump(Path('evaluation/prefix_verification.json'),dict(exact=True,point=20000,training_episodes=400,
         original_transitions=20000,updates=15200,model_sha256=models,verified_development_rollouts=30,
         historical_validation_sha256=digest(OLD/p),replicated_validation_sha256=digest(p)))
    print('PREFIX VERIFIED: exact 20,000 transitions, 400 physics traces, 15,200 updates and 30 rollouts',flush=True)


def rng_state(space_or_rng):
    rng=getattr(space_or_rng,'np_random',space_or_rng)
    return None if rng is None else rng.get_state()


def archive(path, agent, mixed, demos, sampler, replay, space, env, managers, updates):
    u=env.unwrapped
    snapshot=dict(
        checkpoint_sha256=digest(path),step=replay.size,update_cycles=updates,
        actor_optimizer=agent.actor_optimizer.state_dict(),critic_optimizer=agent.critic_optimizer.state_dict(),
        normalizers={k:vars(n) for k,n in [('observation',agent.o_norm),('goal',agent.g_norm)]},
        pools={k:dict(current_size=p.current_size,stored=p.n_transitions_stored,capacity=p.size,
                      buffers={name:data[:p.current_size].copy() for name,data in p.buffers.items()})
               for k,p in [('mixed',mixed),('demo',demos)]},
        online={k:d[:replay.size].copy() for k,d in replay.data.items()},
        rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                 her=sampler.rng.get_state(),her_audit=sampler.audit_rng.get_state(),
                 diagnostic_replay=replay.rng.get_state(),exploration_space=rng_state(space),
                 environment_space=rng_state(u.action_space),environment=rng_state(u._np_random)),
        next_reset_seed=735010000+replay.size//50,reset_requires_rebuild=u._activated>=0,
        activation=u._activated,constraint=u._contact_constraint,rebuild_count=managers.recreated,
        audit_counts=dict(agent.audit))
    assert all(int(state['step'])==updates*2 for opt in ('actor_optimizer','critic_optimizer')
               for state in snapshot[opt]['state'].values())
    torch.save(snapshot,str(path.with_suffix('.training.pt')))
