"""Build the thesis data tables from archived experiment records."""
import csv,json
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
SCRIPTS='非复现工作归档/实验与视频/多随机种子稳定性实验/统计结果.json'
REACH='NeedleReachRL-v0'
FIXED='NeedlePickRL-v0'
ORG='NeedlePickOrg3B-v0'
rows=[]
def read(p):return json.loads((ROOT/p).read_text())
def add(stage,task,method,kind,evidence,**kw):
    assert (ROOT/evidence).exists(),evidence
    rows.append(dict(阶段=stage,任务=task,方法=method,记录类型=kind,证据='../'+str(evidence),**kw))
def train(stage,task,method,seed,p,layouts,unique=None,remark=''):
    d=read(p)
    n=d.get('online_steps',d.get('environment_steps',0))
    c=d.get('counts',{})
    a=c.get('rl_actor',d.get('actor_updates',d.get('optimizer_update_pairs',0)))
    b=c.get('critic',d.get('critic_updates',d.get('optimizer_update_pairs',0)))
    add(stage,task,method,'训练',p,训练种子=seed,实际执行在线步=n,计入去重在线步=n if unique is None else unique,
        检查点步数=n,Actor强化学习更新=a,Critic更新=b,BC分支或单独更新=c.get('bc_actor',0),
        示范条数=d.get('demo_episodes',0),示范转移=d.get('demo_steps',0),
        实际布局数=layouts,评价方式='在线训练记录',备注=remark)
def ev(stage,task,method,seed,step,p,n,layout,native,stable,error=None,remark='',mode='开发验证',**extra):
    add(stage,task,method,'对照评价' if method.casefold() in ('oracle','random') else '冻结评价',p,
        训练种子=seed,检查点步数=step,实际布局数=layout,评价方式=mode,回合数=n,原生末步成功=native,
        稳定成功=stable,最终误差中位数mm='' if error is None else f'{error:.4f}',备注=remark,**extra)
def reach(stage,method,seed,step,p,mode='不同布局开发验证'):
    d=read(p)
    ev(stage,REACH,method,seed,step,p,d['trials'],d['unique_layouts'],d['final_success'],d['hold_last5'],d['median_final_mm'],mode=mode)
def pick(stage,task,method,seed,step,p,mode,d=None,remark=''):
    d=d if d is not None else read(p)
    ev(stage,task,method,seed,step,p,d['trials'],d['unique_layouts'],d['final_native'],d['stage_counts']['stable'],d['median_final_mm'],
       mode=mode,remark=remark,实际抓取=d['stage_counts']['grasped'])

script_rows=[]
for d in read(SCRIPTS):
    release=d['release_stable']
    row=[d['task'],d['source'],d['trials'],d['unique_initial_observation_goal_pairs'],
         (d['first_success_step'] or {}).get('count',''),(d['sequence_complete'] or {}).get('count',''),
         (d['full_success'] or {}).get('count',''),(d['hold_success'] or {}).get('count',''),'' if release is None else release['count'],d['errors']]
    script_rows.append(row)
    add('前期',d['source'],'Oracle','脚本批测',SCRIPTS,实际布局数=row[3],评价方式='任务特定脚本与保持协议',
        回合数=row[2],稳定成功=row[7],脚本完整成功=row[6],备注='布局数按初始观测与目标签名，任务间判据不同')
assert len(script_rows)==18 and sum(r[2] for r in script_rows)==360
dirs=['needle_reach_1A_pass','needle_reach_1A_final','needle_reach_smoke_s20261125','needle_reach_smoke_verified']
for i,name in enumerate(dirs):
    train('1A',REACH,'DDPG',20261125,f'1A/results/{name}/training_summary.json',12,600 if i==0 else 0,
          'PASS 主运行' if i==0 else '同种子精确复验列入实际执行量，去重预算计零')
for policy in ('initial','trained'):
    p=f'1A/results/needle_reach_1A_pass/{policy}_inference.json'
    d=read(p)['episodes']
    ev('1A',REACH,policy,20261125,600 if policy=='trained' else 0,p,len(d),len(d),sum(x['final_native_success'] for x in d),'',mode='独立工程推理')
for stage,method in [('1B','DDPG'),('1B-HER','DDPG+HER')]:
    train(stage,REACH,method,71251,f'{stage}/logs/seed_71251/summary.json',400)
    for point in (5000,10000,15000,20000):reach(stage,method,71251,point,f'{stage}/evaluation/seed_71251_step_{point:06d}.json')
for key,name in [('random','Random'),('oracle','Oracle'),('untrained','初始 Actor')]:
    reach('1B',name,'',0,f'1B/evaluation/baseline_{key}.json')
for seed in (71254,71255,71256):
    train('1B-Final',REACH,'DDPG+HER',seed,f'1B-Final/logs/seed_{seed}/summary.json',400)
    for point in (5000,10000,15000,20000):reach('1B-Final','DDPG+HER',seed,point,f'1B-Final/evaluation/seed_{seed}_step_{point:06d}.json')
r=read('1B-Final/evaluation/results.json')
selection=read('1B-Final/evaluation/selection.json')
for key,d in r['test'].items():
    seed=int(key.split('_')[-1]) if '_' in key else ''
    chosen=selection['models'][str(seed)]['selected'] if key.startswith('trained_') else None
    step=chosen if isinstance(chosen,int) else chosen['step'] if chosen else 0
    ev('1B-Final',REACH,'DDPG+HER' if chosen else key,seed,step,f'1B-Final/evaluation/test_{key}.json',100,100,
       d['final_success'],d['hold_last5'],d['median_final_mm'],mode='封存测试，稳定为末五步到达')
for key in ('random','oracle','initial'):
    pick('2A',FIXED,key,'',0,f'2-NeedlePick/evaluation/baseline_{key}.json','固定布局诊断')
for key,method in [('ddpg','DDPG'),('her','DDPG+HER')]:
    train('2B',FIXED,method,72401,f'2-NeedlePick/logs/{key}/summary.json',1)
    for point in (5000,10000,15000,20000):pick('2B',FIXED,method,72401,point,f'2-NeedlePick/evaluation/{key}_{point:06d}.json','固定布局诊断')
for key,name,end in [('bc','BC-only',15000),('ddpgbc','DDPGBC',20000)]:
    train('2C',FIXED,name,72401,f'2C-NeedlePick-Demo/logs/{key}/summary.json',1)
    for point in range(end//(5 if key=='bc' else 4),end+1,end//(5 if key=='bc' else 4)):
        pick('2C',FIXED,name,72401,point if key!='bc' else 0,f'2C-NeedlePick-Demo/evaluation/{key}_{point:06d}.json','固定布局诊断',
             remark=f'{point} 次 BC 更新' if key=='bc' else '')
for stage,seeds in [('2-Final',(72411,72412,72413)),('2D-Checkpoint',(72421,72422,72423))]:
    for seed in seeds:train(stage,FIXED,'DDPGBC',seed,f'{stage}/logs/seed_{seed}/summary.json',1)
for key,d in read('2-Final/evaluation/results.json')['test'].items():
    step=6000 if key=='bc' else 20000 if key in ('ddpg','her') or key.startswith('ddpgbc_') else 0
    seed=int(key.split('_')[-1]) if '_' in key else 72401 if key in ('bc','ddpg','her') else ''
    pick('2-Final',FIXED,key,seed,0 if key=='bc' else step,f'2-Final/evaluation/test_{key}.json','固定布局 100 轮',d,remark='BC 6,000 次更新' if key=='bc' else '')
for seed,groups in read('2D-Checkpoint/evaluation/results.json')['pair_counts'].items():
    used=set()
    for label,d in groups.items():
        if d['source'] in used:continue
        used.add(d['source'])
        mode='固定布局 100 轮，末次模型与选中模型共用' if groups['A']['source']==groups['B']['source'] else f'固定布局 100 轮，{label} 组'
        ev('2D',FIXED,'DDPGBC',seed,d['checkpoint'],f"2D-Checkpoint/evaluation/test_{d['source']}.json",100,1,d['native'],d['stable'],d['median_final_mm'],mode=mode,实际抓取=d['grasped'])
for point in (15000,20000):
    pick('2D 历史复核',FIXED,'DDPGBC',72413,point,f'2D-Checkpoint/evaluation/historical_{point}.json','固定布局事后诊断')
for task,pattern,remark in [('needle_pick_RL','random_50_66*.json','50步'),('needle_pick_RL','random_150_66*.json','150步延长诊断'),
                           (ORG,'org_50_66*.json','原8种子'),(ORG,'org_50_67*.json','预定30个新布局')]:
    paths=sorted((ROOT/'3A-RandomLayout/evaluation').glob(pattern))
    d=[json.loads(x.read_text()) for x in paths]
    ev('3A',task,'Oracle','',0,'3A-RandomLayout/evaluation/layouts.csv',len(d),len({x['layout']['signature'] for x in d}),
       sum(x['final_native'] for x in d),sum(x['stages']['stable'] for x in d),mode='脚本可行性',remark=remark)
train('3B 工程预检',ORG,'DDPGBC',73500,'3B-RandomLayout-DDPGBC/logs/seed_73500/summary.json',22)
train('3B',ORG,'DDPGBC',73501,'3B-RandomLayout-DDPGBC/logs/seed_73501/summary.json',400)
assert read('3C-RandomLayout-Extension/evaluation/prefix_verification.json')['exact']
train('3C',ORG,'DDPGBC',73501,'3C-RandomLayout-Extension/logs/seed_73501/summary.json',600,10000,
      '前20,000步与3B精确一致。新增200布局、Actor与Critic各16,000次')
for stage,folder,points in [('3B','3B-RandomLayout-DDPGBC',(5000,10000,15000,20000)),('3C','3C-RandomLayout-Extension',(20000,25000,30000))]:
    for point in points:pick(stage,ORG,'DDPGBC',73501,point,f'{folder}/evaluation/seed_73501_{point:06d}.json','不同布局开发验证',
            remark='与3B同检查点精确复核' if stage=='3C' and point==20000 else '')
for key in ('random','oracle','initial'):
    pick('3B',ORG,key,73501 if key=='initial' else '',0,f'3B-RandomLayout-DDPGBC/evaluation/baseline_{key}.json','不同布局开发验证')
for key in ('random','oracle','initial','trained'):
    pick('3D',ORG,'DDPGBC' if key=='trained' else key,73501 if key in ('trained','initial') else '',
         30000 if key=='trained' else 0,f'3D-Final-Evaluation/evaluation/{key}.json','独立封存100布局')

fields=['阶段','任务','方法','记录类型','训练种子','实际执行在线步','计入去重在线步','检查点步数','Actor强化学习更新',
        'Critic更新','BC分支或单独更新','示范条数','示范转移','实际布局数','评价方式','回合数','原生末步成功',
        '脚本完整成功','实际抓取','稳定成功','最终误差中位数mm','备注','证据']
with (OUT/'EXPERIMENT_MASTER_TABLE.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
header=['任务','环境','轮数','唯一初始签名','任一原生标志','航点序列完成','完整成功','稳定保持','释放稳定','运行异常']
with (OUT/'figures/多任务脚本实验表.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(header);w.writerows(script_rows)
md=lambda r:'| '+' | '.join(map(str,r))+' |'
(OUT/'figures/多任务脚本实验表.md').write_text('# 十八项脚本任务定量汇总\n\n'+'\n'.join(md(r) for r in [header,['---']*len(header),*script_rows])+
 '\n\n分母每项 20 轮。空白表示原协议未统计。实际布局数按初始观测与目标组合计数。指标按任务历史协议定义。 [原始逐次结果](../../非复现工作归档/实验与视频/多随机种子稳定性实验/逐次结果.csv)\n')
print(len(rows),sum(r.get('实际执行在线步',0) for r in rows),sum(r.get('计入去重在线步',0) for r in rows))
