from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
D=Path(__file__).resolve().parent/'reports'
if Path('C:/Windows/Fonts/msyh.ttc').exists():
 font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
 plt.rcParams['font.family']='Microsoft YaHei'
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':11})
fig,axes=plt.subplots(2,3,figsize=(15.2,8))
pc=pd.read_csv(D/'pick_curves.csv')
pa=pd.read_csv(D/'pick_assessment.csv')
for j,(task,title) in enumerate([('reach','到达目标'),('fixed','固定抓针'),('random','随机布局抓针')]):
 if j==0:
  tr=pd.read_csv(D/'curves.csv')
  ev=pd.read_csv(D/'validation.csv').rename(columns={'final':'full'})
 else:
  tr=pc[pc.task==task]
  ev=pa[(pa.task==task)&(pa.phase=='val')]
 for i,(df,y) in enumerate([(tr,'ret'),(ev,'full')]):
  ax=axes[i,j]
  for engine,color,label,style in [('B','#146383','PyBullet','-'),('I','#c35724','Isaac Sim','--')]:
   p=df[df.engine==engine].pivot(index='step',columns='seed',values=y)
   assert p.shape==(400 if i==0 else (9 if j==0 else 4),3)
   ax.plot(p.index/1000,p.mean(1),label=label,c=color,ls=style,marker=None if i==0 else ('o' if engine=='B' else 'x'),lw=2)
   ax.fill_between(p.index.values/1000,p.min(1).values,p.max(1).values,color=color,alpha=.12)
  if i==0:ax.set_title(title,fontsize=15,pad=12);ax.set_ylim(-52,2)
  else:
   ax.yaxis.set_major_formatter(PercentFormatter(1))
   ax.set_ylim(-.04,1.06);ax.axhline(.9,ls=':',lw=1,c='#707579')
   ax.set_xlabel('在线训练步数（千步）')
  ax.set_xticks([0,5,10,15,20]);ax.grid(axis='y',alpha=.23)
axes[0,0].set_ylabel('训练回报 · 近 20 回合')
axes[1,0].set_ylabel('无噪声验证成功率')
fig.suptitle('SurRoL 双平台从头训练结果',x=.07,y=.97,ha='left',fontsize=21)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,frameon=False,loc='upper right',bbox_to_anchor=(.97,.974))
fig.text(.07,.046,'线为三个训练种子的均值，阴影为种子范围。点为验证，虚点线为 90% 门槛。到达看末步距离，抓针要求完整抓取。固定抓针仅有一个布局。')
fig.subplots_adjust(top=.83,bottom=.17,left=.073,right=.975,wspace=.26,hspace=.27)
fig.savefig(D/'overview.png',dpi=155)
fig.savefig(D/'overview_preview.png',dpi=65)
