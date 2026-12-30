from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
O=D/'results';O.mkdir(exist_ok=True)
for f,h in json.loads((D/'kit_manifest.json').read_text()).items():assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
df=pd.read_csv(D/'verified.csv')
assert len(df)==10872 and not df.duplicated(['engine','task','seed','phase','step','layout']).any()
by=['task','engine','seed']
tr=df[df.phase=='train'].copy()
te=df[df.phase=='test'].copy()
v=df[df.phase=='val'].groupby(by+['step'])[['ret','full','final','mm']].mean().reset_index()
v.to_csv(O/'validation.csv',index=False)
rows=[]
for (task,k,s),g in tr.groupby(by):
 assert len(g)==400 and g.step.iloc[-1]==20000 and g.updates.iloc[-1]==15200
 t=te.query('task==@task and engine==@k and seed==@s')
 val=v.query('task==@task and engine==@k and seed==@s')
 assert len(t)==(10 if task=='fixed' else 100)
 assert len(val)==(9 if task=='reach' else 4)
 flags=val.full.values>=.90
 indices=np.flatnonzero(flags[1:]&flags[:-1])
 first,confirm=(val.step.values[indices[0]:indices[0]+2] if indices.size else ('',''))
 rows.append(dict(task=task,engine=k,seed=s,train_ret=g.ret.mean(),seconds=g.seconds.sum(),first=first,confirm=confirm,**t[['ret','full','final','mm','touch','grasp','lift']].mean().to_dict()))
a=pd.DataFrame(rows)
a.to_csv(O/'seeds.csv',index=False)
print(a[['task','engine','seed','first','confirm','ret','full','final']].to_string(index=False))
print(a.groupby(['task','engine'])[['train_ret','seconds','ret','full','final','mm','touch','grasp','lift']].mean().round(4).to_string())
for task,g in te.groupby('task'):
 p=g.pivot(index=['seed','layout'],columns='engine',values='full')
 assert not p.isna().any().any()
 d=(p.I-p.B).unstack().values
 print(task,'I-B by seed',d.mean(1),'only I / only B',int((d==1).sum()),int((d==-1).sum()))
 if task=='random':
  print('conditional percentile',np.percentile(np.random.RandomState(830).choice(d.mean(0),(20000,100)).mean(1),[2.5,97.5]))
  print(v[v.task==task].groupby(['engine','step']).full.mean())
goals=df[df.task=='reach'].pivot(index=['seed','phase','step','layout'],columns='engine',values='goal')
print('reach z gap mm',np.mean([(json.loads(i)-np.array(json.loads(b)))[2]*200 for i,b in zip(goals.I,goals.B)]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False})
fig,axs=plt.subplots(2,3,figsize=(14,7.6))
for j,(task,label) in enumerate([('reach','到达目标'),('fixed','固定抓针'),('random','随机布局抓针')]):
 for i,(src,col) in enumerate([(tr,'ret'),(v,'full')]):
  ax=axs[i,j]
  for k,c,ls,mark,title in [('B','#146383','-','o','PyBullet'),('I','#cc632c','--','x','Isaac Sim')]:
   p=src.query('task==@task and engine==@k').pivot(index='step',columns='seed',values=col)
   if not i:p=p.rolling(20,min_periods=1).mean()
   x=p.index.values/1000
   ax.plot(x,p.mean(1),color=c,ls=ls,marker=mark if i else None,label=title,lw=2)
   ax.fill_between(x,p.min(1).values,p.max(1).values,color=c,alpha=.12)
  ax.grid(axis='y',alpha=.2);ax.set_xticks([0,5,10,15,20])
  if not i:ax.set_ylim(-52,2);ax.set_title(label,fontsize=15,pad=12)
  else:
   ax.set_ylim(-.04,1.06);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.axhline(.9,c='gray',ls=':',lw=.8);ax.set_xlabel('在线训练步数（千步）')
axs[0,0].set_ylabel('训练回报 · 近 20 回合');axs[1,0].set_ylabel('无噪声验证成功率')
fig.suptitle('SurRoL 双平台独立训练    /    抓针使用各自平台的示范',x=.07,y=.97,ha='left',fontsize=18)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False,bbox_to_anchor=(.98,.97))
fig.text(.07,.04,'线为三个种子的均值，阴影为种子范围。到达看末步距离，抓针看完整成功。固定任务只有一个布局。下排为验证集，终测另列。')
fig.subplots_adjust(top=.82,bottom=.17,left=.075,right=.97,wspace=.26,hspace=.29)
for name,dpi in [('overview',160),('preview',65)]:fig.savefig(O/(name+'.png'),dpi=dpi)
