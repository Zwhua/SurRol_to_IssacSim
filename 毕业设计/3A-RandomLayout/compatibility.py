"""Check the existing demo loader, normalization and HER without optimizer steps."""
from pathlib import Path
from types import SimpleNamespace
import json
from common import gym, np, reset, initialize, dimensions, torch, dump
from her_replay import AuditedSampler, repository_buffer, weights_digest
from agents.ddpgbc import DDPGBC
from utils.rl_utils import init_buffer
from instrument import sample, episode_summary, layout

cfg=json.loads(Path('../2D-Checkpoint/configs/protocol.json').read_text())
initialize(680001,2)
gym.register(id='AuditDemo-v0',entry_point='surrol.tasks.needle_pick_org:NeedlePick',max_episode_steps=50)
states,actions,infos,records=[],[],[],[]
for seed in range(680001,680004):
    env=gym.make('AuditDemo-v0')
    try:
        obs=reset(env,seed)
        scene=layout(env,obs)
        observations=[obs]
        moves,info_rows,trace=[],[],[]
        prev=None
        for step in range(1,51):
            action=env.get_oracle_action(obs)
            obs,r,done,info=env.step(action.copy())
            observations.append(obs)
            moves.append(action)
            info_rows.append(info)
            row=sample(env,obs,action,step,r,info['is_success'],prev)
            prev=row['constraint']
            trace.append(row)
        outcome=episode_summary(trace)
        records.append(dict(seed=seed,signature=scene['signature'],stable=outcome['stages']['stable']))
        if outcome['stages']['stable']:
            states.append(observations)
            actions.append(moves)
            infos.append(info_rows)
    finally:env.close()
env=gym.make('AuditDemo-v0')
try:
    obs=reset(env,680001)
    dims=dimensions(env,obs)
    sampler=AuditedSampler(env,cfg['experiment_her'],680004)
    agent=DDPGBC(dict(dims,act_rand_sampler=env.action_space.sample),sampler,SimpleNamespace(**cfg['agent']))
    before=weights_digest(agent.state_dict())
    buffer=repository_buffer(dims,cfg,sampler)
    path=Path('evaluation/org_demo_smoke.npz')
    np.savez_compressed(path,obs=np.asarray(states,dtype=object),acs=np.asarray(actions),info=np.asarray(infos,dtype=object))
    init_buffer(SimpleNamespace(demo_path=str(path),num_demo=len(states)),buffer,agent,True)
    batch=buffer.sample()
    cmd=agent.get_action(obs,noise=False)
    assert np.isfinite(cmd).all() and (abs(cmd)<=1).all()
    for norm in (agent.o_norm,agent.g_norm):
        assert np.isfinite(norm.mean).all() and (norm.std>0).all() and np.isfinite(norm.std).all()
    assert before==weights_digest(agent.state_dict()) and not agent.actor_optimizer.state and not agent.critic_optimizer.state
    dump(Path('evaluation/compatibility.json'),dict(attempts=records,loaded_episodes=int(buffer.current_size),
        dimensions=dims,sampling=sampler.last,actor_action=cmd.tolist(),optimizer_updates=0))
finally:env.close()
