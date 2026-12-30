from native_env import D,open_app,np,sys,json
import argparse,time
p=argparse.ArgumentParser()
p.add_argument('--tasks',nargs='+',default=['random','fixed','reach'])
p.add_argument('--agent',default=None)
p.add_argument('--seed',type=int,default=81711)
p.add_argument('--quick',action='store_true')
args=p.parse_args()
app=open_app()
try:
 import torch,yaml
 sys.path.insert(0,str(D/'framework'))
 from runtime import environments
 from trainers.native_trainer import RLTrainer
 from agents.factory import AGENTS
 from agents.bc import BC
 from utils.general_utils import AttrDict,set_seed_everywhere
 from needle_reach import NeedleReach
 from needle_pick import NeedlePick
 from org_task import OrgNeedlePick
 AGENTS['BC']=BC
 torch.set_num_threads(2)
 def config(path):
  return AttrDict(yaml.safe_load(path.read_text(encoding='utf8')))
 for task in args.tasks:
  name=args.agent or ('ddpg' if task=='reach' else 'ddpgbc')
  cfg=config(D/'framework/configs/train.yaml')
  a=config(D/('framework/configs/agent/'+name+'.yaml'))
  for k,v in list(a.items()):
   if isinstance(v,str) and 'e-' in v:a[k]=float(v)
  a.sampler=AttrDict(a.sampler);a.device='cpu'
  root=D/'standalone'/('%s_%s_%s_%d'%(task,name,args.seed,time.time_ns()))
  root.mkdir(parents=True)
  cfg.update(task=task,device='cpu',agent=a,cwd=str(root),mpi=AttrDict(num_workers=1),seed=args.seed,
    n_seed_steps=0 if args.quick else a.n_seed_steps,n_train_steps=100 if args.quick else 20000,
    n_eval=2 if args.quick else 4,n_save=1,n_log=2 if args.quick else 400,n_eval_episodes=1 if args.quick else (3 if task=='fixed' else 30),
    num_demo=0 if task=='reach' else 30,demo_path=str(root/'expert.npz'),use_wb=False,dont_save=False)
  if cfg.num_demo:
   f=D/'demo/I'/task;obs=[];actions=[]
   for s in json.loads((f/'accepted.json').read_text()):
    with np.load(f/('%s.npz'%s)) as z:
     assert z['full']
     obs.append([dict(observation=x,achieved_goal=g,desired_goal=z['goal']) for x,g in zip(z['x'],z['ag'])]);actions.append(z['a'])
   assert len(obs)==30
   np.savez(cfg.demo_path,obs=obs,acs=actions)
  (root/'config.json').write_text(json.dumps(cfg))
  environments.task=task;environments.seed=args.seed
  environments.validation=json.loads((D/(task+'.json')).read_text(encoding='utf-8-sig'))['validation_seeds'][:cfg.n_eval_episodes]
  from extensions import create
  environments.env=create(task)
  try:
   set_seed_everywhere(args.seed)
   trainer=RLTrainer(cfg)
   assert trainer.buffer.current_size==trainer.demo_buffer.current_size==cfg.num_demo
   before={k:v.detach().clone() for k,v in trainer.agent.state_dict().items()}
   trainer.train()
   assert trainer.global_step==cfg.n_train_steps
   ck=next((root/'model').glob('*.pth'))
   # Trusted file created immediately above in a new, private run directory.
   state=torch.load(ck,map_location='cpu',weights_only=False)
   assert all(torch.equal(v,state['state_dict'][k]) for k,v in trainer.agent.state_dict().items())
   assert any(not torch.equal(v,before[k]) for k,v in trainer.agent.state_dict().items() if k.startswith('actor.'))
   assert not any(k.startswith('pybullet') for k in sys.modules)
   from evaluate_local import assess
   held=assess(trainer.agent,environments.env,task,state,root,args.quick)
   assert not any(k.startswith("pybullet") for k in sys.modules)
   report=dict(task=task,agent=name,quick=args.quick,held_out=held,steps=trainer.global_step,episodes=trainer.global_episode,demos=trainer.demo_buffer.current_size,buffer=trainer.buffer.current_size,score=float(state['score']))
   (root/'done.json').write_text(json.dumps(report))
   print(report,flush=True)
  finally:environments.env.close()
finally:app.close()



