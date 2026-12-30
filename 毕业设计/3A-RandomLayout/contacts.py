"""Read every robot contact with the scene while replaying baseline actions."""
from pathlib import Path
import json
from common import gym, reset, bullet, dump
from instrument import layout
gym.register(id='AuditContact-v0',entry_point='surrol.tasks.needle_pick_RL:NeedlePickRL',max_episode_steps=50)
results={}
for seed in range(660001,660009):
    env=gym.make('AuditContact-v0')
    try:
        obs=reset(env,seed)
        u=env.unwrapped
        source=json.loads(Path(f'evaluation/random_50_{seed}.json').read_text())
        assert layout(env,obs)==source['layout']
        rows=[]
        for row in source['trace']:
            action=env.get_oracle_action(obs)
            assert action.tolist()==row['physical']['action']
            obs,*_=env.step(action)
            points=[]
            for p in bullet.getContactPoints(bodyA=u.psm1.body):
                name=bullet.getBodyInfo(p[2])[1].decode()
                points.append(dict(body=name,robot_link=p[3],object_link=p[4],gap=p[8],force=p[9]))
            rows.append(dict(step=row['physical']['step'],wp=row['pre']['wp'],contacts=points))
        results[str(seed)]=rows
    finally:env.close()
dump(Path('evaluation/scene_contacts.json'),results)
