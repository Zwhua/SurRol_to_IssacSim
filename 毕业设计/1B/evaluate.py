"""Evaluate frozen policies in independent processes on preselected layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from common import bullet, digest, dimensions, dump, forbid_oracle, gym, initialize, make_agent, np, parameter_vector, reset, torch


def layout(env, obs):
    u=env.unwrapped
    pos, orn=bullet.getBasePositionAndOrientation(u.obj_id)
    state={key: np.asarray(obs[key]).tolist() for key in ('observation','achieved_goal','desired_goal')}
    state.update(needle_position=list(pos),needle_quaternion=list(orn))
    rounded={k:np.round(v,8).tolist() for k,v in state.items()}
    state['signature']=hashlib.sha256(json.dumps(rounded,sort_keys=True).encode()).hexdigest()
    return state


def rollout(cfg, seeds, policy, model=None, record=None):
    from infer import overlay
    import imageio.v2 as imageio
    initialize(0,cfg['torch_threads'])
    env=gym.make(cfg['env'],render_mode='rgb_array' if record else None)
    try:
        if policy!='oracle':forbid_oracle(env)
        dims=dimensions(env,reset(env,seeds[0]));agent=None
        if policy in ('untrained','trained'):
            if model:
                checkpoint=torch.load(str(model),map_location='cpu',weights_only=True)
                assert json.loads(checkpoint['dimensions_json'])==dims
                assert json.loads(checkpoint['config_json'])['agent']==cfg['agent']
            # Baseline initializer must match the first predeclared training seed.
            torch.manual_seed(cfg['train_seeds'][0])
            agent=make_agent(env,cfg,dims)
            if model:
                assert (checkpoint['optimizer_updates']==0)==(policy=='untrained')
                agent.load_state_dict(checkpoint['model'])
                for key,norm in [('observation',agent.o_norm),('goal',agent.g_norm)]:
                    norm.mean=checkpoint['normalizers'][key]['mean'].numpy().copy()
                    norm.std=checkpoint['normalizers'][key]['std'].numpy().copy()
                probe={k:v.numpy() for k,v in checkpoint['probe'].items()}
                np.testing.assert_allclose(agent.get_action(probe,noise=False),checkpoint['probe_action'].numpy(),atol=1e-7,rtol=0)
            agent.eval().requires_grad_(False);before=parameter_vector(agent)
            norms=[(n.mean.copy(),n.std.copy()) for n in (agent.o_norm,agent.g_norm)]
        rows=[];t0=time.monotonic()
        for seed in seeds:
            obs=reset(env,seed);initial=layout(env,obs); trace=[]
            scale=1000/env.unwrapped.SCALING
            dist=lambda: float(np.linalg.norm(obs['achieved_goal']-obs['desired_goal'])*scale)
            rng=np.random.RandomState(seed+700000)
            writer=imageio.get_writer(str(record),fps=5,codec='libx264') if record else None
            try:
                if writer:writer.append_data(overlay(env.render('rgb_array'),policy,seed,0,dist(),False))
                for step in range(1,51):
                    if agent: action=agent.get_action(obs,noise=False)
                    elif policy=='oracle':action=env.get_oracle_action(obs)
                    else:action=rng.uniform(env.action_space.low,env.action_space.high).astype('float32')
                    obs,reward,done,info=env.step(action.copy());success=bool(info['is_success']);err=dist()
                    assert reward==int(success)-1 and np.isfinite(err)
                    trace.append(dict(step=step,action=action.tolist(),reward=float(reward),success=success,error_mm=err))
                    if writer:writer.append_data(overlay(env.render('rgb_array'),policy,seed,step,err,success))
                    if done:break
                assert done and step==env.spec.max_episode_steps and info.get('TimeLimit.truncated')
            finally:
                if writer:writer.close()
            hits=[r['step'] for r in trace if r['success']]
            rows.append(dict(seed=seed,layout=initial,steps=step,ever_success=bool(hits),final_success=trace[-1]['success'],
                 first_success_step=hits[0] if hits else None, min_error_mm=min(r['error_mm'] for r in trace),final_error_mm=trace[-1]['error_mm'],
                 goal_steps=len(hits),hold_last5=all(r['success'] for r in trace[-cfg['hold_window']:]),episode_return=sum(r['reward'] for r in trace),trace=trace))
        if agent:
            assert torch.equal(before,parameter_vector(agent))
            for n,(mean,std) in zip((agent.o_norm,agent.g_norm),norms):
                np.testing.assert_array_equal(n.mean,mean);np.testing.assert_array_equal(n.std,std)
        return {'policy':policy,'trials':len(rows),'unique_layouts':len({r['layout']['signature'] for r in rows}),
                'ever_success':sum(r['ever_success'] for r in rows),'final_success':sum(r['final_success'] for r in rows),
                'hold_last5':sum(r['hold_last5'] for r in rows),'median_final_mm':float(np.median([r['final_error_mm'] for r in rows])),
                'median_min_mm':float(np.median([r['min_error_mm'] for r in rows])),'evaluation_env_steps':sum(r['steps'] for r in rows),
                'wall_seconds':time.monotonic()-t0,'checkpoint_sha256':digest(model) if model else None,'rows':rows}
    finally:env.close()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('policy',choices=['random','oracle','untrained','trained']);ap.add_argument('output',type=Path)
    ap.add_argument('--split',choices=['validation','test'],default='validation');ap.add_argument('--model',type=Path);ap.add_argument('--seed',type=int);ap.add_argument('--video',type=Path);args=ap.parse_args()
    cfg=json.loads(Path('configs/protocol.json').read_text())
    seeds=cfg[args.split+'_seeds'] if args.seed is None else [args.seed]
    assert args.policy!='trained' or args.model
    assert not args.video or len(seeds)==1
    result=rollout(cfg,seeds,args.policy,args.model,args.video);dump(args.output,result)
    print({k:v for k,v in result.items() if k!='rows'},flush=True)

if __name__=='__main__':main()
