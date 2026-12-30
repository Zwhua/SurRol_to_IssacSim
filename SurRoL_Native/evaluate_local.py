from native_env import D,sys,np,json,reset
from extensions import transition
def assess(agent,env,task,state,root,quick):
 agent.load_state_dict(state['state_dict'])
 agent.o_norm=state['o_norm'];agent.g_norm=state['g_norm']
 agent.eval()
 cfg=json.loads((D/(task+'.json')).read_text(encoding='utf-8-sig'))
 ids=list(range(730001,730101)) if task=='random' else cfg['test_seeds'][:10 if task=='fixed' else 100]
 assert len(ids)==(10 if task=='fixed' else 100)
 assert not set(ids)&set(cfg['validation_seeds'])
 if quick:ids=[899901]
 rows=[]
 for s in ids:
  o=reset(env,task,s);a=[];r=[];c=[];x=[];ag=[]
  for t in range(50):
   x.append(o['observation'])
   u=agent.get_action(o,noise=False)
   o,v,end,q=transition(env,u)
   assert end==(t==49)
   a.append(u);r.append(v);c.append(q);ag.append(o['achieved_goal'])
  r=np.array(r);a=np.array(a);c=np.array(c)
  full=bool(r[-1]==0)
  if task=='peg':full=bool(full and c[:,2].any() and not c[-1,2] and max(c[:,3])>5)
  elif task!='reach':full=bool(c[:,3].max()>5 and ((r[-5:]==0)&c[-5:,:2].any(1)&(c[-5:,2]>0)&(a[-5:,4]<0)).all())
  np.savez_compressed(root/('eval_%s.npz'%s),obs=x,ag=ag,actions=a,reward=r,contact=c,goal=o['desired_goal'])
  rows.append(dict(layout=s,full=int(full),final=int(r[-1]==0),reward=float(sum(r))))
 (root/'evaluation.json').write_text(json.dumps(rows,indent=1))
 return float(np.mean([row['full'] for row in rows]))
