"""Frozen policy evaluation and optional video for the native 50-step task."""
import argparse
import json
from pathlib import Path
import time

from common import digest, dimensions, dump, forbid_oracle, initialize, make_agent, np, parameter_vector, torch
from instrument import Episodes, STAGES, episode_summary, layout, sample


def overlay(rgb,label,seed,row):
    from PIL import Image,ImageDraw
    image=Image.fromarray(rgb)
    draw=ImageDraw.Draw(image)
    draw.rectangle((0,0,image.width,40),fill=(20,28,42))
    draw.text((8,6),f'NeedlePick | {label} | seed {seed} | step {row["step"]:02d}',fill='white')
    draw.text((8,22),f'Error {row["goal_mm"]:.1f} mm  Lift {row["lift_mm"]:.1f} mm  Grasp {int(row["grasped"])}  Goal {int(row["success"])}',fill='white')
    return np.asarray(image)


def rollout(cfg,policy,seeds,model=None,video=None,label=None):
    initialize(cfg['train_seeds'][0],cfg['torch_threads'])
    episodes=Episodes(bool(video))
    writer=None
    if video:
        import imageio.v2 as imageio
        writer=imageio.get_writer(str(video),fps=cfg['video_fps'],codec='libx264')
    trials=[]
    agent=None
    started=time.monotonic()
    try:
        for seed in seeds:
            env,obs=episodes.start(seed)
            if policy!='oracle':forbid_oracle(env)
            initial=layout(env,obs)
            if agent is None and policy in ('initial','trained'):
                dims=dimensions(env,obs)
                agent=make_agent(env,cfg,dims)
                if model:
                    ckpt=torch.load(str(model),map_location='cpu',weights_only=True)
                    assert json.loads(ckpt['dimensions_json'])==dims
                    assert (ckpt['optimizer_updates']>0)==(policy=='trained')
                    agent.load_state_dict(ckpt['model'])
                    for key,norm in (('observation',agent.o_norm),('goal',agent.g_norm)):
                        norm.mean=ckpt['normalizers'][key]['mean'].numpy().copy()
                        norm.std=ckpt['normalizers'][key]['std'].numpy().copy()
                    probe={k:v.numpy() for k,v in ckpt['probe'].items()}
                    np.testing.assert_allclose(agent.get_action(probe),ckpt['probe_action'].numpy(),atol=1e-7,rtol=0)
                agent.eval().requires_grad_(False)
                weights=parameter_vector(agent)
                stats=[(n.mean.copy(),n.std.copy()) for n in (agent.o_norm,agent.g_norm)]
            rng=np.random.RandomState(seed+700000)
            trace=[]
            prev=None
            if writer:
                writer.append_data(overlay(env.render('rgb_array'),label,seed,sample(env,obs,None,0,0,False,None)))
            for step in range(1,env.spec.max_episode_steps+1):
                if agent: action=agent.get_action(obs,noise=False)
                elif policy=='oracle':action=env.get_oracle_action(obs)
                else:action=rng.uniform(env.action_space.low,env.action_space.high).astype('float32')
                obs,reward,done,info=env.step(action.copy())
                assert bool(done)==(step==env.spec.max_episode_steps)
                hit=bool(info['is_success'])
                assert float(reward)==int(hit)-1
                row=sample(env,obs,action,step,float(reward),hit,prev)
                prev=row['constraint']
                if policy=='oracle':row['waypoints_remaining']=sum(x is not None for x in env.unwrapped._waypoints)
                trace.append(row)
                if writer:writer.append_data(overlay(env.render('rgb_array'),label,seed,row))
            assert info.get('TimeLimit.truncated')
            trials.append(dict(seed=seed,layout=initial,trace=trace,**episode_summary(trace)))
        if agent:
            assert torch.equal(parameter_vector(agent),weights)
            for norm,(mean,std) in zip((agent.o_norm,agent.g_norm),stats):
                np.testing.assert_array_equal(norm.mean,mean)
                np.testing.assert_array_equal(norm.std,std)
    finally:
        if writer:writer.close()
        episodes.close()
    return dict(policy=policy,trials=len(trials),unique_layouts=len({r['layout']['signature'] for r in trials}),
                recreated_after_activation=episodes.recreated,wall_seconds=time.monotonic()-started,
                checkpoint_sha256=digest(model) if model else None,
                stage_counts={k:sum(r['stages'][k] for r in trials) for k in STAGES},
                final_native=sum(r['final_native'] for r in trials),
                native_without_grasp_steps=sum(r['native_without_grasp'] for r in trials),
                stable_grasp_only=sum(r['stable_grasp_only'] for r in trials),
                median_final_mm=float(np.median([r['final_mm'] for r in trials])),
                median_nearest_mm=float(np.median([r['nearest_mm'] for r in trials])),rows=trials)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('policy',choices=['random','oracle','initial','trained'])
    parser.add_argument('output',type=Path)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--video',type=Path)
    parser.add_argument('--label')
    args=parser.parse_args()
    cfg=json.loads(Path('configs/protocol.json').read_text())
    assert args.model is not None or args.policy!='trained'
    assert not args.video or args.seed is not None
    assert not args.output.exists()
    seeds=cfg['validation_seeds'] if args.seed is None else [args.seed]
    result=rollout(cfg,args.policy,seeds,args.model,args.video,args.label or args.policy)
    dump(args.output,result)
    print({k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':main()
