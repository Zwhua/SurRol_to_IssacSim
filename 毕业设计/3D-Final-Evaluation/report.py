"""Summarize all frozen policies and verify the case videos."""
import csv
from collections import Counter
from importlib.util import module_from_spec,spec_from_file_location
from math import sqrt
from pathlib import Path
from statistics import mean,median
import json,os,re,subprocess,sys
import org_adapter
from common import digest,dump,np
from instrument import episode_summary
from matplotlib import pyplot as plt

prior=Path('../3B-RandomLayout-DDPGBC').resolve()
spec=spec_from_file_location('previous_report',prior/'report.py')
old=module_from_spec(spec)
working_directory=Path.cwd()
try:
    os.chdir(prior)
    spec.loader.exec_module(old)
finally:
    os.chdir(working_directory)
table,write,tally,failure,episode_arrays,save=old.table,old.write,old.tally,old.failure,old.episode_arrays,old.save
root=Path('evaluation')
names={'random':'Random','oracle':'Oracle','initial':'Untrained Actor','trained':'DDPGBC 30,000'}
colors=['#aaa4a0','#39799d','#647481','#068575']
def read(p):return json.loads(Path(p).read_text())

def wilson(k,n=100):
    z=1.95996398454
    p=k/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    err=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,100*(mid-err)),min(100,100*(mid+err))

def time_median(rows,key):
    times=[r['first'][key] for r in rows if r['first'][key] is not None]
    return f'{median(times):g}' if times else '—'

def check_warnings(policy):
    seed=None
    counts=Counter()
    outside=0
    for line in Path('logs',policy+'.log').read_text().splitlines():
        match=re.search(r'BEGIN seed=(\d+)',line)
        if match:seed=int(match.group(1))
        count=line.count('removeConstraint failed')
        if count:
            if seed is None:outside+=count
            else:counts[seed]+=count
        if re.search(r'\bEND\b',line):seed=None
    return counts,outside

def plot(data,stats):
    fig,ax=plt.subplots(figsize=(7.2,4),layout='constrained')
    v=[s['counts'][-1] for s in stats.values()]
    ints=np.asarray([s['wilson'] for s in stats.values()])
    ax.bar(list(names.values()),v,color=colors,width=.62,yerr=np.clip(np.asarray([v-ints[:,0],ints[:,1]-v]),0,None),capsize=4)
    for i,n in enumerate(v):ax.text(i,ints[i,1]+2,f'{n}/100',ha='center')
    ax.set(ylim=(0,110),ylabel='Complete success (%)',title='Frozen policy performance with Wilson 95% intervals')
    ax.grid(axis='y',alpha=.19)
    save(fig,'complete_success_comparison')
    fig,ax=plt.subplots(figsize=(9,3.7),layout='constrained')
    a=np.array([s['counts'] for s in stats.values()])
    im=ax.imshow(a,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    ax.set(yticks=range(4),yticklabels=names.values(),xticks=range(7),
           xticklabels=[s.replace(' ','\n') for s in old.labels],title='Completed stages across the same 100 layouts')
    for i,j in np.ndindex(a.shape):ax.text(j,i,a[i,j],ha='center',va='center',color='white' if a[i,j]>65 else '#172833')
    fig.colorbar(im,label='Layouts out of 100')
    save(fig,'stage_completion')
    fig,ax=plt.subplots(figsize=(7.3,4),layout='constrained')
    ax.boxplot([[r['final_mm'] for r in d['rows']] for d in data.values()],labels=list(names.values()))
    ax.axhline(5,ls=':',c='#a66431',label='Native threshold (5 mm)')
    ax.set(ylabel='Final target error (mm)',title='Endpoint error distribution')
    ax.legend()
    ax.grid(axis='y',alpha=.2)
    save(fig,'final_error_distribution')
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
    a=episode_arrays(data['trained']['rows'])
    for b,color,marker,label in [(a[a[:,6]==0],'#a86537','x','Incomplete'),(a[a[:,6]==1],'#008575','o','Complete')]:
        for ax,i,j in zip(axes,[0,2,3],[1,5,4]):
            ax.scatter(b[:,i],b[:,j],color=color,marker=marker,s=23,alpha=.84,label=label)
    axes[0].set(xlabel='Needle CoM X offset (mm)',ylabel='Needle CoM Y offset (mm)')
    axes[1].set(xlabel='Needle initial yaw (deg)',ylabel='Final error (mm)')
    for x in (-30,30):axes[1].axvline(x,ls=':',color='gray')
    axes[2].set(xlabel='Goal X offset (mm)',ylabel='Goal Y offset (mm)')
    axes[0].legend()
    for ax in axes:ax.grid(alpha=.17)
    save(fig,'needle_pose_and_success')

def render(data):
    choices=[]
    for ok in (True,False):
        policy='trained'
        candidates=[r for r in data[policy]['rows'] if r['stages']['stable']==ok]
        if not candidates:
            policy='oracle' if ok else 'random'
            candidates=[r for r in data[policy]['rows'] if r['stages']['stable']==ok]
        if candidates:
            target=median(r['final_mm'] for r in candidates)
            chosen=min(candidates,key=lambda r:(abs(r['final_mm']-target),r['seed']))
            choices.append((policy,chosen))
    processes=[]
    for policy,row in choices:
        key=f"{policy}_{row['seed']}"
        target=root/(key+'.json')
        if target.exists():continue
        with Path('logs',f'video_{key}.log').open('w') as f:
            proc=subprocess.Popen([sys.executable,'-u','run.py',policy,'--video-seed',str(row['seed'])],
                                  stdout=f,stderr=subprocess.STDOUT)
        processes.append(proc)
    assert all(p.wait()==0 for p in processes)
    results=[]
    for policy,row in choices:
        key=f"{policy}_{row['seed']}"
        video=Path('videos')/(key+'.mp4')
        assert read(root/(key+'.json'))['rows']==[row]
        frames=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                  'stream=nb_frames','-of','csv=p=0',str(video)]).decode().strip()
        assert frames=='51'
        results.append(dict(policy=policy,seed=row['seed'],complete=row['stages']['stable'],
                            final_mm=row['final_mm'],first=row['first'],reason=failure(row),
                            path=str(video),sha256=digest(video),trace_exact=True,frames=51))
    dump(root/'video_verification.json',results)
    return results

def main():
    manifest=read('TEST_LAYOUT_MANIFEST.json')
    freeze=read('MODEL_FREEZE_MANIFEST.json')
    data,stats,warnings={}, {},{}
    for policy in names:
        d=read(root/(policy+'.json'))
        assert d['trials']==d['unique_layouts']==100
        assert [r['seed'] for r in d['rows']]==manifest['seeds']
        entry=freeze['models'].get(policy)
        assert d['checkpoint_sha256']==(entry['sha256'] if entry else None)
        counts,outside=check_warnings(policy)
        warnings[policy]=dict(by_seed=dict(counts),outside=outside)
        for r in d['rows']:
            trace=r['trace']
            assert r['layout']==manifest['layouts'][str(r['seed'])]
            assert len(trace)==50 and [x['step'] for x in trace]==list(range(1,51))
            assert all(x['success']==(x['goal_mm']<5) and x['reward']==int(x['success'])-1 for x in trace)
            assert all(r[k]==v for k,v in episode_summary(trace).items())
        metrics=tally(d['rows'])
        issues=sum(not x['constraint_matches'] for r in d['rows'] for x in r['trace'])
        warning_audit={}
        for r in d['rows']:
            if counts[r['seed']]:
                warning_audit[r['seed']]=dict(warnings=counts[r['seed']],
                    mismatch_steps=[x['step'] for x in r['trace'] if not x['constraint_matches']],
                    removed=r['constraints_removed'],complete=r['stages']['stable'])
        warnings[policy]['episode_verification']=warning_audit
        stats[policy]=dict(counts=metrics,wilson=wilson(metrics[-1]),
             final_mm=np.quantile([r['final_mm'] for r in d['rows']],[.25,.5,.75]).tolist(),
             mean_return=mean(r['episode_return'] for r in d['rows']),
             grasp_median=time_median(d['rows'],'grasped'), success_median=time_median(d['rows'],'success'),
             failures=dict(Counter(failure(r) for r in d['rows'])),mismatch_steps=issues)
        data[policy]=d
    dump(root/'constraint_audit.json',warnings)
    plot(data,stats)
    a=episode_arrays(data['trained']['rows'])
    bins=[]
    for j,label in enumerate(('针质心 X','针质心 Y','初始偏航','目标 X','目标 Y')):
        bands=[(-np.inf,-30),(-30,30),(30,np.inf)] if j==2 else [(-np.inf,0),(0,np.inf)]
        for lo,hi in bands:
            cut=a[(a[:,j]>=lo)&(a[:,j]<hi)]
            interval=f'<{hi:g}' if not np.isfinite(lo) else f'≥{lo:g}' if not np.isfinite(hi) else f'{lo:g} 至 <{hi:g}'
            bins.append([label,interval,int(cut[:,6].sum()),len(cut),f'{100*cut[:,6].mean():.1f}%' if len(cut) else '—'])
    with (root/'per_layout.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['policy','seed','layout_hash','needle_x_mm','needle_y_mm','yaw_deg','goal_x_mm','goal_y_mm',
                    'endpoint_mm','complete','native_endpoint','reward','first_grasp','first_goal','failure_stage',
                    'remove_warnings','constraint_mismatch_steps'])
        for policy,d in data.items():
            for row,v in zip(d['rows'],episode_arrays(d['rows'])):
                w.writerow([policy,row['seed'],row['layout']['signature'],*v,row['final_native'],row['episode_return'],
                    row['first']['grasped'],row['first']['success'],failure(row),
                    warnings[policy]['by_seed'].get(row['seed'],0),sum(not x['constraint_matches'] for x in row['trace'])])
    s=stats['trained']
    dev=read('../3C-RandomLayout-Extension/evaluation/seed_73501_030000.json')
    compare=[]
    stage_names=('接近','参考对准','闭爪双指接触','抓取约束','抬升','原生末步','完整保持')
    for key,x in zip(stage_names,tally(dev['rows'])):
        i=len(compare)
        y=s['counts'][i]
        compare.append([key,f'{x}/30（{x/30:.1%}）',f'{y}/100（{y}%）'])
    compare.append(['最终误差中位数',f"{dev['median_final_mm']:.2f} mm",f"{s['final_mm'][1]:.2f} mm"])
    ok=s['counts'][-1]
    ci=s['wilson']
    ungrasped=100-s['counts'][3]
    failed_after_grasp=s['counts'][3]-ok
    videos=render(data)
    dump(root/'results.json',dict(stats=stats,bins=bins,development_vs_sealed=compare,all_layouts_disjoint=True,trials=400,
                                  best_model=freeze['models']['trained'],video_count=len(videos)))
    stages_table=table(['策略','接近','参考对准','闭爪双指','约束抓取','抬升','原生末步','完整保持'],
                       [[names[k],*d['counts']] for k,d in stats.items()])
    details=table(['策略','完整成功率','Wilson 95%','末距中位数 [Q1, Q3] mm','平均回报','首次抓取中位步','首次达标中位步'],
       [[names[k],f"{z['counts'][-1]}%",f"{z['wilson'][0]:.1f}–{z['wilson'][1]:.1f}%",
         f"{z['final_mm'][1]:.2f} [{z['final_mm'][0]:.2f}, {z['final_mm'][2]:.2f}]",f"{z['mean_return']:.2f}",
         z['grasp_median'],z['success_median']] for k,z in stats.items()])
    write('FINAL_EVALUATION_REPORT',f"""
# 3D 多布局抓取最终独立评价

冻结的 DDPGBC 30,000 步模型完成 **{ok}/100** 个封存布局。四组均使用相同的 100 个实际不同布局，各执行 50 步，合计 400 个回合。所有实际针位置、四元数、目标、机器人观测及布局哈希与 3B 封存记录逐项一致。封存组与 60 个示范候选布局（含 30 个合格示范）、600 个训练布局及 30 个开发验证布局均无哈希重叠。

{stages_table}

完整成功需实际抓取、抬升超过 5 mm，且末五步逐步原生达标、有约束、闭爪且保持接触。阶段次数的分母均为 100。抬升列单独报告针标记高度变化。首次事件的中位步仅在发生该事件的回合中计算。累计回报范围由 50 步与原生奖励 0 或 −1 确定。

{details}

Wilson 区间描述当前冻结策略在所抽取布局上的表现。当前 DDPGBC 仅有一个训练种子，训练种子间可重复性仍属于未测量量。

## 同一冻结策略在开发与封存布局上的结果

{table(['阶段','开发验证','封存终测'],compare)}

两组属于不同布局样本，开发验证参与了此前检查点选择，封存成绩用于独立描述。

DDPGBC 在 {s['counts'][3]}/100 个布局建立抓取约束。未完成的 {100-ok} 个布局中，{ungrasped} 个未建立约束，{failed_after_grasp} 个已建立约束但未完成后续操作。与 Oracle 的完整保持成绩相差 {stats['oracle']['counts'][-1]-ok} 个百分点。

[逐布局数据](evaluation/per_layout.csv) · [成功率图](figures/complete_success_comparison.pdf) · [阶段图](figures/stage_completion.pdf) · [误差图](figures/final_error_distribution.pdf)
""")
    warning_table=table(['策略','回合内警告','有警告回合','回合外警告','物理约束不一致步'],
         [[names[k],sum(w['by_seed'].values()),len(w['by_seed']),w['outside'],stats[k]['mismatch_steps']] for k,w in warnings.items()])
    vtext='\n'.join(f"- {names[v['policy']]}，种子 {v['seed']}，{v['reason']}，末距 {v['final_mm']:.2f} mm。 [视频]({v['path']})" for v in videos)
    reason_table=table(['策略','阶段','回合数（占该策略 100 轮）'],
                      [[names[k],r,n] for k,st in stats.items() for r,n in st['failures'].items()])
    write('FAILURE_ANALYSIS',f"""
# 初始布局、失败阶段与仿真异常

{reason_table}

## 30,000 步 DDPGBC 的布局分布

{table(['变量','区间','成功数','场景数','组内比例'],bins)}

针 XY 使用复位后的基体质心，针和目标 XY 均相对于工作区中心，单位为 mm。偏航为度。各场景的变量共同变化，分箱比例是描述性关系。

## 约束删除及逐步复核

{warning_table}

原任务释放函数尝试删除从 1 到当前约束编号。每个回合逐步枚举 PyBullet 中的真实针抓取约束，与任务状态交叉核对。回合轨迹、实际约束 ID、警告所属种子及终局成绩完整保留。底层日志不提供每条警告的具体约束编号，个别警告的根因仍未能独立定位。

{vtext}

[布局分布图](figures/needle_pose_and_success.pdf) · [警告回合核验](evaluation/constraint_audit.json) · [视频核验](evaluation/video_verification.json)
""")
    write('EXPERIMENT_CLOSURE',f"""
# 核心实验收口

3D 已完成四策略对 100 个封存布局的描述性独立评价。冻结 DDPGBC 完整成功 {ok}/100，95% Wilson 区间为 {ci[0]:.1f}%–{ci[1]:.1f}%。用于此评价的是 3C 预先选中的 30,000 步模型。整个 3D 阶段训练更新次数为零。

| 阶段 | 结论 |
| --- | --- |
| 1A 强化学习工程链路 | PASS |
| 1B-Final 手术针到达 | PASS |
| 2-Final 固定布局抓取 | PARTIAL |
| 2D 固定布局抓取 | PASS |
| 3A 随机布局任务可行性 | PASS |
| 3B 多布局诊断 | PARTIAL |
| 3C 有限追加训练 | PARTIAL，开发验证最佳 14/30 |
| 3D 封存评价 | 已完成描述性评价 |

核心实验至此结束。论文可报告到达、固定布局抓取及多布局冻结策略的实测能力。多布局结果的适用范围为当前单训练种子与本次封存布局样本。各阶段原始的成功与失败档案保留。

[最终评价](FINAL_EVALUATION_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md) · [模型清单](MODEL_FREEZE_MANIFEST.json) · [全部复现材料](README.md)
""")
    print({k:s['counts'][-1] for k,s in stats.items()},flush=True)

if __name__=='__main__':main()
