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
tr=pd.read_csv(D/'pick_curves.csv')
va=pd.read_csv(D/'pick_assessment.csv') if (D/'pick_assessment.csv').exists() else pd.DataFrame()
for task,group in tr.groupby('task'):
 fig,axes=plt.subplots(2,2,figsize=(12,7.6))
 name='固定场景 · 同一布局重复重置' if task=='fixed' else '随机布局 · 每次验证 30 个场景'
 steps=group.groupby('seed').step.max()
 fig.suptitle('抓针重新训练   /   '+name,x=.075,ha='left',fontsize=17)
 fig.text(.075,.908,'已核验配对步数    '+'      '.join(f'{s}   {v:,} / 20,000' for s,v in steps.items()),color='#455567')
 for ax,key,ylabel in zip(axes.flat,['ret','grasp','full','val'],['训练回报','训练中建立夹持约束的比例','训练中完整抓取比例','无探索噪声验证 · 完整抓取比例']):
  for model,color,title,style in [('B','#146383','PyBullet','-'),('I','#cc632c','Isaac Sim','--')]:
   if key=='val':
    if va.empty:continue
    subset=va.query('task==@task and engine==@model and phase=="val"')
   else:subset=group.query('engine==@model')
   if subset.empty:continue
   p=subset.pivot(index='step',columns='seed',values='full' if key=='val' else key)
   ax.plot(p.index,p.mean(1),color=color,ls=style,lw=2,label=title,marker=('o' if model=='B' else 'x') if key=='val' else None)
   if p.shape[1]>1:ax.fill_between(p.index.values,p.min(1).values,p.max(1).values,color=color,alpha=.11)
  ax.set_title(ylabel,loc='left',pad=9)
  ax.set_xlim(0,max(5000,steps.max()) if key!='val' else 20500)
  if key=='val' and not ax.lines:ax.text(.5,.55,'尚无完整验证批次',transform=ax.transAxes,ha='center',color='#667788')
  if key!='ret':ax.set_ylim(-.04,1.05);ax.yaxis.set_major_formatter(PercentFormatter(1))
  else:ax.set_ylim(-52,2)
  ax.grid(axis='y',alpha=.22)
 axes[0,0].legend(frameon=False,ncol=2,loc='upper left')
 fig.text(.075,.035,'横轴为在线训练步数。训练值取最近 20 回合（初期取已有回合）。线为该步已有种子的均值，阴影为范围。')
 fig.subplots_adjust(left=.078,right=.96,bottom=.13,top=.81,hspace=.43,wspace=.25)
 fig.savefig(D/('pick_'+task+'.png'),dpi=144)
 plt.close(fig)
