"""Audit the unchanged environment and HER using isolated real rollouts."""
import json
from pathlib import Path

from common import bullet, dimensions, dump, gym, initialize, np, reset
from her_replay import AuditedSampler, repository_buffer, to_episode
from instrument import ENV, episode_summary, layout, sample
from train import OnlineReplay


def main():
    cfg=json.loads(Path('configs/protocol.json').read_text())
    initialize(cfg['train_seeds'][0],cfg['torch_threads'])
    env=gym.make(ENV)
    try:
        obs=reset(env,620001)
        u=env.unwrapped
        start=layout(env,obs)
        dims=dimensions(env,obs)
        horizon=env.spec.max_episode_steps
        assert horizon==50 and dims==dict(obs=19,goal=3,act=5,max_action=1.0)
        assert u.obj_link1==1 and not u._contact_approx and not u.block_gripper
        facts=dict(entry_point=env.spec.entry_point,dimensions=dims,horizon=horizon,
                   env_scale=u.SCALING,goal_world=u.goal.tolist(),workspace_world=u.workspace_limits1.tolist(),
                   threshold=u.distance_threshold,physics_step=bullet.getPhysicsEngineParameters()['fixedTimeStep'],
                   duration=u._duration,initial=start,grasp_link=u.psm1.EEF_LINK_INDEX,tip_link=u.psm1.TIP_LINK_INDEX)
        replay=OnlineReplay(100,dims,128,1)
        sampler=AuditedSampler(env,cfg['experiment_her'],72403)
        buffer=repository_buffer(dims,cfg,sampler)
        traces={}
        for policy in ('oracle','random'):
            obs=reset(env,620001)
            previous=None
            rng=np.random.RandomState(1320001)
            trace=[]
            for step in range(1,51):
                action=env.get_oracle_action(obs) if policy=='oracle' else rng.uniform(-1,1,5).astype('float32')
                nxt,reward,done,info=env.step(action.copy())
                hit=bool(info['is_success'])
                row=sample(env,nxt,action,step,float(reward),hit,previous)
                previous=row['constraint']
                trace.append(row)
                replay.add(obs,action,reward,nxt,hit,done,bool(info.get('TimeLimit.truncated')),620001,step,None)
                obs=nxt
            buffer.store_episode(to_episode(replay.data,replay.size-50,replay.size))
            traces[policy]=dict(trace=trace,**episode_summary(trace))
            if policy=='oracle':
                assert trace[-1]['grasped']
                state_before=int(u._activated)
                held=trace[-1]['constraint']
                next_obs=reset(env,620001)
                facts['reset_after_latched_before']=state_before
                facts['reset_after_latched_after']=int(u._activated)
                facts['reset_after_latched_constraint']=u._contact_constraint
                facts['reset_after_latched_layout_signature']=layout(env,next_obs)['signature']
                assert state_before>=0 and u._contact_constraint is None
                env.close()
                env=gym.make(ENV)
                u=env.unwrapped
                assert layout(env,reset(env,620001))['signature']==start['signature']
        state={k:v[:buffer.current_size].copy() for k,v in buffer.buffers.items()}
        counters=[]
        for _ in range(32):
            batch=buffer.sample()
            ep,step,future,_,_=sampler.records[-1].T
            raw_index=ep*50+step
            np.testing.assert_array_equal(batch['obs_next'],replay.data['obs_next'][raw_index])
            np.testing.assert_array_equal(batch['dones'],replay.data['dones'][raw_index])
            need=np.array([traces[('oracle','random')[e]]['trace'][t]['grasped'] for e,t in zip(ep,step)])
            moved=np.array([traces[('oracle','random')[e]]['trace'][t]['lifted'] for e,t in zip(ep,step)])
            expected=(np.linalg.norm(batch['ag_next']-batch['g'],axis=-1)<u.distance_threshold).astype(int)-1
            np.testing.assert_array_equal(expected,batch['r'][:,0])
            np.testing.assert_array_equal(replay.data['r'][raw_index,0],sampler.records[-1][:,4])
            virtual=(future>=0)&(expected==0)
            counters.append(dict(**sampler.last,virtual_zero_with_constraint=int((virtual&need).sum()),
                                 virtual_zero_with_lift=int((virtual&moved).sum()),
                                 virtual_zero_without_constraint=int((virtual&~need).sum())))
        assert all(np.array_equal(v,buffer.buffers[k][:buffer.current_size]) for k,v in state.items())
        dump(Path('evaluation/task_probe.json'),facts)
        dump(Path('evaluation/grasp_probe.json'),traces)
        audit={key:sum(x[key] for x in counters) for key in counters[0]}
        audit.update(compatible=True,source_steps=100,oracle_steps_audit_only=50,random_steps_audit_only=50,
                     samples_asarray_columns=['episode','step','future_or_minus1','training_reward','native_reward'])
        dump(Path('evaluation/her_probe.json'),audit)
        np.savez_compressed('evaluation/her_probe_draws.npz',draws=np.stack(sampler.records),
                            **{k:v[:replay.size] for k,v in replay.data.items()})
        print(facts)
        print(audit)
    finally:
        env.close()


if __name__=='__main__': main()
