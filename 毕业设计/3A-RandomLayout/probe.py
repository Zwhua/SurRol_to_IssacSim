"""Instrument the original Oracle on both sides of each env.step call."""
import argparse
from pathlib import Path
import json
import imageio.v2 as imageio
from common import gym, np, bullet as pb, reset, dump
from instrument import sample, layout, episode_summary
from evaluate_pick import overlay

SOURCES = {'random':'needle_pick_RL:NeedlePickRL', 'org':'needle_pick_org:NeedlePick',
           'fixed':'needle_pick_RL_2:NeedlePickRL'}


def run(kind, seed, horizon, video=False):
    alias = 'Audit' + kind.capitalize() + str(horizon) + '-v0'
    if alias not in gym.envs.registry.env_specs:
        gym.register(id=alias, entry_point='surrol.tasks.'+SOURCES[kind], max_episode_steps=horizon)
    env = gym.make(alias,render_mode='rgb_array' if video else None)
    writer = None
    try:
        obs = reset(env, seed)
        u = env.unwrapped
        assert u._activated == -1 and u._contact_constraint is None
        initial = layout(env, obs)
        name = f'{kind}_{horizon}_{seed}'
        if video:
            writer=imageio.get_writer('videos/'+name+'.mp4',fps=5,codec='libx264')
            writer.append_data(overlay(env.render('rgb_array'),kind,seed,sample(env,obs,None,0,0,False,None)))
        trace, prior = [], None
        for step in range(1,horizon+1):
            state = obs['observation']
            i = next((i for i,w in enumerate(u._waypoints) if w is not None),None)
            before = dict(wp=i,eef=state[:3].tolist(),yaw=float(state[5]))
            if i is not None:
                w = u._waypoints[i].copy()
                raw = (w[:3]-state[:3])/(.01*u.SCALING)
                norm = raw/max(1,np.max(np.abs(raw)))
                yaw = w[3]-state[5]
                dy = np.clip(yaw,-.4,.4)
                pos_ok = bool(np.linalg.norm(.4*norm)*.01/.4 < 1e-4)
                yaw_ok = bool(abs(dy)<.01)
                expected = np.r_[norm*.4,dy,w[4]]
                before.update(target=w.tolist(),raw_xyz=raw.tolist(),normalized_xyz=norm.tolist(),
                    xyz_error_mm=float(np.linalg.norm(w[:3]-state[:3])*1000/u.SCALING),
                    yaw_error=float(yaw),wrapped_yaw_error=float((yaw+np.pi)%(2*np.pi)-np.pi),
                    pos_ok=pos_ok,yaw_ok=yaw_ok)
            else:
                expected = np.array([0,0,0,0,-.5])
            action = env.get_oracle_action(obs)
            np.testing.assert_allclose(action,expected,rtol=0,atol=1e-13)
            if i is not None:
                before['advanced']=u._waypoints[i] is None
                assert before['advanced']==(pos_ok and yaw_ok)
            before.update(command_dxyz_world=(action[:3]*.01*u.SCALING).tolist(),
                          command_dyaw_rad=float(action[3]*np.deg2rad(20)))
            obs,r,done,info=env.step(action.copy())
            assert done==(step==horizon)
            phys=sample(env,obs,action,step,float(r),bool(info['is_success']),prior)
            prior=phys['constraint']
            trace.append(dict(pre=before,physical=phys))
            if writer:writer.append_data(overlay(env.render('rgb_array'),kind,seed,phys))
        outcome=episode_summary([row['physical'] for row in trace])
        end_activation=u._activated
        end_constraint=u._contact_constraint
        reset(env,seed)
        return dict(seed=seed,source=SOURCES[kind],horizon=horizon,layout=initial,
                    needle_yaw_after_reset_rad=pb.getEulerFromQuaternion(initial['needle_quaternion'])[2],
                    reset_probe=[int(end_activation),end_constraint,int(u._activated),u._contact_constraint],
                    trace=trace,**outcome)
    finally:
        if writer:writer.close()
        env.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=SOURCES)
    p.add_argument('start',type=int)
    p.add_argument('count',type=int)
    p.add_argument('horizon',type=int)
    p.add_argument('--video',action='store_true')
    a=p.parse_args()
    archive=json.loads(Path('../2D-Checkpoint/evaluation/random_layout_probe.json').read_text())
    old={r['seed']:r for r in archive['rows']}
    for seed in range(a.start,a.start+a.count):
        result=run(a.kind,seed,a.horizon,a.video)
        path=Path(f'evaluation/{a.kind}_{a.horizon}_{seed}.json')
        if a.kind=='random' and seed in old:
            assert result['layout']==old[seed]['layout']
            assert [s['physical'] for s in result['trace'][:50]]==old[seed]['trace']
        if path.exists():assert json.loads(path.read_text())==result
        else:dump(path,result)
        print(seed,result['stages'],result['final_mm'],flush=True)


if __name__=='__main__':main()
