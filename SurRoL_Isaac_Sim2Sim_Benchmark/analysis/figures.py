from results import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager
font_manager.fontManager.addfont('/mnt/c/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8c8d0','axes.axisbelow':True,'axes.unicode_minus':False,'pdf.fonttype':42,'text.color':'#153847','axes.labelcolor':'#153847'})
blue,orange='#196593','#ce5a24'
def plot(y='',x=''):
 fig,ax=plt.subplots(figsize=(8,4.35))
 ax.grid(axis='y',color='#e2edf0')
 ax.set_ylabel(y);ax.set_xlabel(x)
 return ax
def end(name):
 ax=plt.gca()
 if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
 plt.tight_layout()
 for ext in ['png','svg','pdf']:plt.savefig('figures/'+name+'.'+ext,dpi=220,bbox_inches='tight')
 plt.close()
def bars(ax,ticks,vs,leg=['PyBullet','Isaac Sim'],err=None):
 for j,v in enumerate(vs):
  p=ax.bar(np.arange(len(ticks))+(j-.5)*.35,v,.34,label=leg[j],color=[blue,orange][j],yerr=None if err is None else err[j],capsize=3)
  if err is None:ax.bar_label(p,fmt='%.1f',padding=3)
 ax.set_xticks(range(len(ticks)),ticks)
 ax.set_ylim(0,max(1,max(map(max,vs)))*1.23)
ticks=['到达\nn=200','固定单次\nn=1','随机抓取\nn=200','固定扰动\nn=20']
d=[x for x in core if x['task']!='FD']
ax=plot('任务成功率 (%)')
bars(ax,ticks,[[r[k] for r in d] for k in ['Bullet_pct','Isaac_pct']])
end('03_success')
ax=plot('保留率 (%)')
bars(ax,ticks,[[r[k] for r in d] for k in ['PRR_pct','retained_pct']],['成功率之比 PRR','源成功工况保留比例'])
end('04_retention')
case=next(p['case'] for p in lost if p['case'][0]=='P')
for key,func,y in [('07_eef',xyz,'末端高度'),('08_needle',needle,'针标记高度')]:
 ax=plot(y+' (mm)','控制步     '+case)
 for k,l,col in [('BA','PyBullet',blue),('IA','Isaac Sim',orange)]:
  ax.plot(func(read(case,k))[:,2],label=l,color=col,lw=2)
 end(key)
ax=plot('末端位置差 (mm)','相同动作序列的控制步')
for t,col,l in zip('RFP',[blue,'#198478',orange],['到达','固定','随机']):
 v=np.array([np.linalg.norm(xyz(read(r['case'],'BA'))-xyz(read(r['case'],'IX')),axis=1) for r in replay if r['case'][0]==t])
 if len(v):ax.plot(v.mean(0),color=col,label=l+' n='+str(len(v)))
end('09_replay')
ax=plot('累计满足前序条件的工况 (%)','随机抓取，每端 200 个工况')
for k,l,col in [('BA','PyBullet',blue),('IA','Isaac Sim',orange)]:
 v=[x['cumulative']/x['n']*100 for x in events if x['task']=='P' and x['platform']==k]
 ax.plot(['接近','对齐','闭合','双指接触','约束','提升','持针到达','保持'],v,'o-',color=col,label=l,lw=2)
ax.set_ylim(0,105);end('10_stages')
ax=plot()
ax.grid(False)
v=np.array([[x[k] for k in ('both','lost','gained','neither')] for x in d])
ax.imshow(v/v.sum(1)[:,None],cmap='Blues',vmin=0,vmax=1,aspect='auto')
ax.set_xticks(range(4),['双成功','仅源成功','仅目标成功','双失败']);ax.set_yticks(range(4),[x.split(chr(10))[0] for x in ticks])
for (r,k),value in np.ndenumerate(v):ax.text(k,r,str(value),ha='center',va='center',color='white' if value/v[r].sum()>.55 else '#153847',size=16)
end('11_pairs')
ax=plot('首次未满足的条件（工况数）','随机抓取，每端 200 个工况')
bars(ax,['接近','对齐','闭合','双指接触','约束','提升','持针到达','保持'],[[x['first_missing'] for x in events if x['task']=='P' and x['platform']==k] for k in ['BA','IA']])
end('12_failure')
ax=plot('环境步 / 秒','按 step 调用计时，含控制器，不含重置')
bars(ax,ticks,[[aggregate(groups[t,k])['steps_s'] for t in ['R','F','P','FJ']] for k in ['BA','IA']]);end('13_speed')
v=[x for x in recovery if x['case'][0]=='P']
ax=plot('成功工况数','随机抓取，配对 n='+str(len(v)))
bars(ax,['适配前后均成功','恢复','遗忘','均失败'],[[sum((x['base'],x['adapt'])==k for x in v) for k in [(1,1),(0,1),(1,0),(0,0)]]],['Isaac Sim 的 M0 和 M1 配对'])
end('15_recovery')
for k,title in [('05_learning','训练回合终点误差 (mm)'),('06_seed','到达测试成功率 (%)'),('14_time','千步训练耗时 (s)')]:
 ax=plot(title,'训练环境步，Reach，每端 3 个种子' if k.startswith('05') else '独立种子，每模型测试 10 个到达工况' if k.startswith('06') else '每端 3 个种子，误差棒为样本标准差')
 if k.startswith('05'):
  for s,l,col in zip('BI',['PyBullet','Isaac Sim'],[blue,orange]):
   z=np.array([[r['final_mm'] for r in load('training_logs/'+s+str(seed)+'/episodes.json')] for seed in (911,912,913)])
   m=z.mean(0);e=z.std(0,ddof=1);x=np.arange(50,1001,50)
   ax.plot(x,m,color=col,label=l+' 均值 ± SD');ax.fill_between(x,np.maximum(0,m-e),m+e,color=col,alpha=.13)
 elif k.startswith('06'):
  bars(ax,['911','912','913'],[[100*x['test_success']/x['test_n'] for x in train if x['platform']==p and x['task']=='R'] for p in 'BI']);ax.set_ylim(0,100)
 else:
  z=np.array([[[a['seconds'] for a in train if a['platform']==p and a['task']==t] for t in 'RFP'] for p in 'BI'])
  bars(ax,['到达','固定抓取','随机抓取'],z.mean(2),err=z.std(2,ddof=1))
 end(k)
for ix,rows in enumerate([[['共享工况','冻结 Actor','逐工况配对'],['显式针位姿与目标','相同权重和归一化','成功率与轨迹误差'],['源端重置记录','两端闭环独立决策','另做同动作开环重放']],[['PyBullet','共享接口','Isaac Sim'],['URDF，长度放大 5 倍','位置除以 5，角度不变','USD，米制场景'],['Gym，4 项返回','50 步，每步 0.2 秒','Gymnasium，5 项返回'],['Bullet 约束','检查接触与持针事件','PhysX 固定关节']]]):
 fig,ax=plt.subplots(figsize=(9,3));ax.axis('off')
 for j,row in enumerate(rows):
  for i,s in enumerate(row):ax.text(.16+.34*i,.85-.24*j,s,ha='center',size=14 if j==0 else 11,color=[blue,'#254655',orange][i],weight='bold' if j==0 else 'normal')
 for x in [.33,.67]:ax.annotate('',xy=(x+.04,.88),xytext=(x-.04,.88),arrowprops=dict(arrowstyle='->' if not ix else '<->',color='#437276'))
 end(['01_framework','02_interface'][ix])

fig,ax=plt.subplots(figsize=(9,4));ax.axis('off')
for x,a,b in [(.16,'状态和目标','10 或 22 维'),(.50,'冻结网络','3 层 × 256，ReLU'),(.84,'动作输出','5 维，tanh')]:
 ax.text(x,.65,a,ha='center',color=blue,size=17)
 ax.text(x,.42,b,ha='center',size=14)
for x in [.33,.67]:ax.annotate('',xy=(x+.04,.66),xytext=(x-.04,.66),arrowprops=dict(arrowstyle='->',color='#437276'))
ax.text(.5,.17,'共用标准化参数，标准化后的输入限制在 [−5, 5]',ha='center')
end('16_network')
ax=plot('整机显存占用 (MiB)','Isaac 训练期间的采样序号，含其他进程')
for off,col,label in zip([0,1000,2000],[blue,orange,'#197a69'],['到达','固定抓取','随机抓取']):
 z=[[int(x['gpu_used_MiB']) for x in csv.DictReader(open('training_logs/I'+str(off+k)+'/resources.csv'))] for k in (911,912,913)]
 ax.plot(np.mean(z,0),label=label+'，3 种子均值',color=col)
ax.set_ylim(bottom=0);end('17_device')
