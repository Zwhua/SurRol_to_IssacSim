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
train=pd.read_csv(D/'curves.csv')
val=pd.read_csv(D/'validation.csv')
status=pd.read_csv(D/'training.csv')
def plot(seeds,name):
 fig,axes=plt.subplots(2,2,figsize=(12.6,7.6))
 for ax,table,key,title,pct in zip(axes.ravel(),[train,train,val,val],['ret','final','final','mm'],['训练回报（最近 20 回合均值）','探索训练末步成功率（最近 20 回合）','无噪声验证末步成功率（每次 30 个布局）','无噪声验证末步平均距离（mm）'],[0,1,1,0]):
  for e,col,label in [('B','#15598B','PyBullet'),('I','#BD5829','Isaac Sim')]:
   df=table.loc[(table.engine==e)&table.seed.isin(seeds)]
   if not len(df):continue
   t=df.pivot(index='step',columns='seed',values=key).dropna()
   if len(t.columns)!=len(seeds):continue
   mid=t.mean(axis=1).values
   ax.plot(t.index,mid,color=col,lw=2,label=label,marker='o' if table is val else None,ms=4)
   if len(seeds)>1:ax.fill_between(t.index,t.min(axis=1).values,t.max(axis=1).values,color=col,alpha=.12)
  ax.set_title(title,loc='left',pad=8,fontsize=12)
  ax.set_xlabel('训练环境步数')
  ax.grid(axis='y',alpha=.22)
  ax.set_xlim(0,max(2100,train[train.seed.isin(seeds)].step.max()*1.02))
  if pct:ax.set_ylim(-.025,1.035);ax.yaxis.set_major_formatter(PercentFormatter(1))
  if key=='ret':ax.set_ylim(-51,1)
  if table is val and pct:ax.axhline(.9,color='grey',ls='--',lw=1)
 full=all(status.loc[status.seed.isin(seeds),'steps']==20000)
 fig.suptitle('NeedleReach 双引擎训练'+('' if full else '（进行中）'),x=.065,y=.98,ha='left',fontsize=17,fontweight='bold')
 fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.987),ncol=2,frameon=False)
 fig.text(.065,.91,'训练种子 '+', '.join(map(str,seeds))+('，折线为种子均值，阴影为最小值至最大值' if len(seeds)>1 else '')+'。虚线标记 90% 验证成功率。',color='#495362')
 fig.subplots_adjust(left=.08,right=.97,bottom=.085,top=.83,hspace=.52,wspace=.22)
 fig.savefig(D/(name+'.png'),dpi=145)
 plt.close(fig)
for seed in sorted(train.seed.unique()):plot([seed],'reach_'+str(seed))
if len(train.seed.unique())==3:plot(list(sorted(train.seed.unique())),'reach_all')
