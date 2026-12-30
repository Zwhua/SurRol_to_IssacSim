import numpy as np,pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
D=Path(__file__).resolve().parent/'reports'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(12,5))
d=pd.read_csv(D/'reach_precision.csv')
for e,c,label in [('B','#15598B','PyBullet'),('I','#BD5829','Isaac Sim')]:
 v=d[d.engine==e]
 for i,key in enumerate(['final_mm','last10_tip_step_mm']):
  x=v[key].sort_values().values
  ax[i].step(np.r_[0,x,5.2 if i==0 else x[-1]],np.r_[0,np.arange(1,301)/300,1],color=c,lw=2,label=label,where='post')
for a,title in zip(ax,['末步距目标的距离（mm）','最后 10 步的平均单步位移（mm）']):
 a.set_title(title,loc='left',pad=12,fontsize=12)
 a.yaxis.set_major_formatter(PercentFormatter(1))
 a.grid(axis='y',alpha=.22)
 a.set_ylim(0,1.05);a.set_xlim(left=0)
ax[0].set_ylabel('累计回合比例')
ax[0].axvline(5,ls='--',lw=1,color='gray')
fig.suptitle('NeedleReach 终测轨迹分布',x=.08,ha='left',fontweight='bold',fontsize=17)
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper right',ncol=2,frameon=False)
fig.text(.08,.035,'每端 3 个种子，各测试同一组 100 个目标。虚线为原任务的 5 mm 判定阈值。',color='#495362')
fig.subplots_adjust(left=.09,right=.97,bottom=.17,top=.77,wspace=.24)
fig.savefig(D/'distance.png',dpi=150)
