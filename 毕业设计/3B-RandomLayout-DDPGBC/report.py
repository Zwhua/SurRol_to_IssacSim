"""Verify experiment artifacts and derive the stage reports and figures."""
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import median
import csv

import org_adapter
from common import digest, dump, np, torch, bullet
from instrument import episode_summary
from matplotlib import pyplot as plt
from summarize import verify_draws

P=Path
cfg=json.loads(P('configs/protocol.json').read_text())
train_dir=P('logs/seed_73501')
points=[5000,10000,15000,20000]
metrics=('approach','aligned','close_contact','grasped','lifted','final_native','stable')
labels=('Approach','Alignment','Bilateral contact','Constraint','Lift','Native endpoint','Complete hold')


def load(path):
    return json.loads(P(path).read_text())


def lines(path):
    with P(path).open() as f:
        return [json.loads(line) for line in f]


def write(name, text):
    P(name+'.md').write_text(text.strip()+'\n')


def table(header, records):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in (header,['---']*len(header),*records))


def model_file(step):
    return P(f'checkpoints/seed_73501/step_{step:06d}.pt')


def valid_data(name,file,layouts):
    result=load(P('evaluation')/file)
    assert result['trials']==result['unique_layouts']==30
    assert [r['seed'] for r in result['rows']]==cfg['validation_seeds']
    for row in result['rows']:
        trace=row['trace']
        assert row['layout']==layouts[str(row['seed'])] and len(trace)==50
        assert all(v['success']==(v['goal_mm']<5) and v['reward']==int(v['success'])-1 for v in trace)
        assert all(row[k]==v for k,v in episode_summary(trace).items())
    if name=='Initial' or name.isdigit():
        assert result['checkpoint_sha256']==digest(model_file(int(name) if name.isdigit() else 0))
    return result


def tally(rows):
    return [sum(r[k] if k=='final_native' else r['stages'][k] for r in rows) for k in metrics]


def failure(r):
    s=r['stages']
    if s['stable']:return '完整成功'
    if s['grasped']:
        if not s['lifted']:return '约束抓取后未抬升'
        if not s['success']:return '抬升后未达目标'
        if not r['final_native']:return '曾达标但末步失去目标'
        return '末五步未完整保持'
    if s['close_contact']:return '闭爪双指接触后未形成约束'
    if s['approach']:return '接近后未形成闭爪双指接触'
    return '未进入接近区'


def episode_arrays(rows):
    data=[]
    for row in rows:
        layout=row['layout']
        euler=bullet.getEulerFromQuaternion(layout['needle_quaternion'])
        data.append([*(np.asarray(layout['needle_position'][:2])-[2.75,0])*200,
                     np.degrees(euler[2]),*(np.asarray(layout['desired_goal'][:2])-[2.75,0])*200,
                     row['final_mm'],int(row['stages']['stable'])])
    return np.array(data)


def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(f'figures/{name}.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def plots(eps,updates,strategies,plots_data,chosen):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for ax,label,keys in [(axes[0,0],'Online native return',['episode_return']),
                          (axes[0,1],'Actor and critic losses',['mixed_actor_loss','mixed_critic_loss']),
                          (axes[1,0],'Demo BC loss',['bc_loss'])]:
        records=eps if keys[0]=='episode_return' else updates
        for key in keys:
            window=20 if records is eps else 400
            avg=np.convolve([r[key] for r in records],np.ones(window)/window,mode='valid')
            ax.plot([r['step'] for r in records][window-1:],avg,label=key.replace('_',' '),lw=1.3)
        ax.set(xlabel='Online interaction step',title=label)
        if len(keys)>1:ax.legend()
        ax.grid(alpha=.18)
    for k,style,name in [(5,'-','Native endpoint'),(6,'--','Complete hold')]:
        axes[1,1].plot(points,[tally(strategies[str(p)]['rows'])[k] for p in points],
                       style,marker='o',label=name)
    axes[1,1].axhline(27,ls=':',color='#906856')
    axes[1,1].set(ylim=(0,31),xlabel='Checkpoint step',title='Independent development validation',ylabel='Layouts out of 30')
    axes[1,1].legend()
    save(fig,'training_and_validation')
    fig,ax=plt.subplots(figsize=(9.5,4.8),layout='constrained')
    data=np.asarray([tally(r['rows']) for r in strategies.values()])
    image=ax.imshow(data,vmin=0,vmax=30,aspect='auto',cmap='YlGnBu')
    ax.set(xticks=range(7),xticklabels=[s.replace(' ','\n') for s in labels],yticks=range(7),yticklabels=list(strategies))
    for i,j in np.ndindex(data.shape):
        ax.text(j,i,data[i,j],ha='center',va='center',color='white' if data[i,j]>17 else '#112033')
    fig.colorbar(image,label='Layouts out of 30')
    save(fig,'stage_completion')
    rows=chosen['rows']
    fig,axes=plt.subplots(2,2,figsize=(8.6,6.4),layout='constrained')
    for ok,color,symbol,name in [(0,'#b46748','x','Incomplete'),(1,'#007a75','o','Complete')]:
        a=plots_data[plots_data[:,6]==ok]
        axes[0,0].scatter(a[:,0],a[:,1],c=color,marker=symbol,label=name)
        axes[0,1].scatter(a[:,2],a[:,5],c=color,marker=symbol,label=name)
        axes[1,0].scatter(a[:,3],a[:,4],c=color,marker=symbol,label=name)
    axes[0,0].set(xlabel='Needle CoM X offset (mm)',ylabel='Needle CoM Y offset (mm)')
    axes[0,1].set(xlabel='Initial needle yaw (deg)',ylabel='Endpoint error (mm)')
    axes[0,1].axhline(5,lw=1,ls=':',c='#666666')
    axes[1,0].set(xlabel='Goal X offset (mm)',ylabel='Goal Y offset (mm)')
    axes[1,1].boxplot([[r['final_mm'] for r in a['rows']] for a in strategies.values()],vert=True)
    axes[1,1].set(xticks=range(1,8),xticklabels=list(strategies),ylabel='Endpoint error (mm)')
    axes[1,1].tick_params(axis='x',rotation=35)
    axes[1,1].axhline(5,lw=1,ls=':',c='#666666')
    for ax in axes.flat:ax.grid(alpha=.2)
    axes[0,0].legend()
    save(fig,'layout_and_error')


def cases_for(chosen,strategies,best):
    cases=[]
    for completed in (True,False):
        pool=[r for r in chosen['rows'] if r['stages']['stable']==completed]
        source=str(best)
        if not pool:
            source='Oracle' if completed else 'Random'
            pool=[r for r in strategies[source]['rows'] if r['stages']['stable']==completed]
        if pool:
            mm=median(r['final_mm'] for r in pool)
            r=min(pool,key=lambda row:abs(row['final_mm']-mm))
            cases.append(dict(source=source,seed=r['seed'],complete=completed,final_mm=r['final_mm'],first=r['first']))
    return cases


def main():
    for path,h in load('configs/locked_sha256.json').items():assert digest(P(path))==h,path
    maps=load('configs/development_layouts.json')
    demo=load('demonstrations/manifest.json')
    trails=load('demonstrations/physical_trajectories.json')['rows']
    assert len(trails)==demo['attempted']
    assert [t['seed'] for t in trails]==cfg['demo_candidates'][:len(trails)]
    assert [t['seed'] for t in trails if t['qualified']]==demo['qualified_seeds']
    assert all(t['qualified']==(t['stages']['stable'] and t['stages']['close_contact']) for t in trails)
    train=load(train_dir/'summary.json')
    smoke=load('logs/seed_73500/summary.json')
    smoke_check=load('evaluation/seed_73500_001100.json')
    assert smoke['online_steps']==1100 and smoke['cycles']==80 and smoke_check['trials']==1
    assert train['initial_weights_sha256']!=smoke['initial_weights_sha256']
    assert train['online_steps']==20000 and train['unique_training_layouts']==400
    eps=lines(train_dir/'episodes.jsonl')
    updates=lines(train_dir/'updates.jsonl')
    assert len(eps)==400 and len(updates)==train['cycles']==15200
    assert train['counts']['rl_actor']==train['counts']['critic']==30400
    assert train['counts']['bc_actor']==15200
    assert all(r['initial']==maps['train'][str(r['seed'])] for r in eps)
    with gzip.open(train_dir/'physical.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            ep=json.loads(line)
            assert ep['initial']==eps[i]['initial']
            assert all(eps[i][k]==v for k,v in episode_summary(ep['trace']).items())
        assert i==399
    probes=[row for row in updates if 'rl_parameter_gradient_l2' in row]
    positive=sum(r['rl_parameter_gradient_l2']>0 and r['online_actor_delta_l2']>0 for r in probes)
    assert positive==len(probes)>0
    with np.load(train_dir/'online_replay.npz',allow_pickle=False) as replay:
        success=(np.linalg.norm(replay['ag_next']-replay['g'],axis=1)<.025)
        assert np.array_equal(success,replay['native_success'][:,0])
        assert int(success.sum())==train['native_success_steps']
        with np.load('demonstrations/oracle_numeric_transitions.npz',allow_pickle=False) as source:
            demos=dict(r=source['native_reward'].reshape(-1,1),
                       ag_next=source['achieved_goal'][:,1:].reshape(-1,3),
                       g=source['desired_goal'][:,1:].reshape(-1,3))
        combined={k:np.concatenate([demos[k],replay[k]]) for k in demos}
    with np.load(train_dir/'optimization_draws.npz',allow_pickle=False) as source:
        mixed,expert=source['draws'].transpose(1,0,2,3)
        assert mixed.shape==expert.shape==(15200,128,5)
        verify_draws(mixed,np.array([r['step']//50+30 for r in updates]),combined,.025)
        verify_draws(expert,np.full(len(updates),30),demos,.025)
        for batch,name in [(mixed,'mixed'),(expert,'demo')]:
            assert np.array_equal((batch[:,:,2]>=0).sum(axis=1),[r[name+'_relabeled'] for r in updates])
    for point in [0,*points]:
        ckpt=torch.load(model_file(point),map_location='cpu',weights_only=True)
        assert ckpt['environment_steps']==point
        assert all(torch.isfinite(v).all() for v in ckpt['model'].values())
        assert all(torch.isfinite(n['mean']).all() and torch.isfinite(n['std']).all() and (n['std']>0).all()
                   for n in ckpt['normalizers'].values())
    files=dict(Random='baseline_random.json',Oracle='baseline_oracle.json',Initial='baseline_initial.json')
    files.update({str(p):f'seed_73501_{p:06d}.json' for p in points})
    strategies={key:valid_data(key,file,maps['validation']) for key,file in files.items()}
    ranking=sorted(points,key=lambda p:(-tally(strategies[str(p)]['rows'])[-1],
          -strategies[str(p)]['final_native'],strategies[str(p)]['median_final_mm'],p))
    best=ranking[0]
    chosen=strategies[str(best)]
    score=tally(chosen['rows'])[-1]
    endpoint=tally(chosen['rows'])[-2]
    records=[]
    validation={}
    for name,data in strategies.items():
        counts=tally(data['rows'])
        ts=[r['first']['success'] for r in data['rows'] if r['first']['success'] is not None]
        records.append([name,*[f'{n}/30' for n in counts],f"{data['median_final_mm']:.2f}",
                        f'{median(ts):g}' if ts else '—'])
        validation[name]=dict(counts=counts,median_final_mm=data['median_final_mm'],first_native_median=median(ts) if ts else None)
    validation_table=table(['策略／检查点','接近','参考对准','闭爪双指','约束','抬升','原生末步','完整保持','中位误差 mm','首次达标中位步'],records)
    write('BASELINE_REPORT',f"""# 开发布局对照策略

三种对照均在相同 30 个实际不同的开发验证布局上独立运行，每轮 50 步。Oracle 为任务内置策略。随机组逐轮从动作范围均匀采样。初始 Actor 使用正式种子在示范归一化之后、任何优化之前的权重。

{table(['策略','接近','参考对准','闭爪双指','约束','抬升','原生末步','完整保持','中位误差 mm','首次达标中位步'],records[:3])}

[Oracle 逐步记录](evaluation/baseline_oracle.json) · [随机对照](evaluation/baseline_random.json) · [初始 Actor](evaluation/baseline_initial.json)
""")
    write('VALIDATION_REPORT',f"""# 多布局独立开发验证

{validation_table}

首次达标中位步只统计曾原生达标的回合。冻结模型同步加载各自归一化。实际布局逐轮与锁定的初始针位置、针方向、目标及机器人状态完全一致。独立评价使用相同 30 布局，每个有 50 步预算。{best:,} 步检查点按事前锁定规则排名第一，完整保持 {score}/30，末步达标 {endpoint}/30。

[分阶段评价图](figures/stage_completion.pdf) · [布局散点及误差](figures/layout_and_error.pdf) · [逐布局数据](evaluation/validation_layouts.csv)
""")
    prefill=sum(r['mixed_prefill_draws'] for r in updates)
    pool_batch=128*15200
    mixed_her=sum(r['mixed_relabeled'] for r in updates)
    demo_her=sum(r['demo_relabeled'] for r in updates)
    stage_counts=table(['阶段','训练期间完成回合'],[(k,n) for k,n in train['stages'].items()])
    removal_warnings=P('logs/train.log').read_text().count('removeConstraint failed')
    q=table(['在线步数区段','混合 Actor 损失均值','混合 Critic 损失均值','BC 损失均值','平均回报'],
          [[f'{p-5000:,}–{p:,}',*[f"{np.mean([r[k] for r in updates if p-5000<r['step']<=p]):.5f}" for k in ('mixed_actor_loss','mixed_critic_loss','bc_loss')],
            f"{np.mean([e['episode_return'] for e in eps if p-5000<e['step']<=p]):.2f}"] for p in points])
    write('TRAINING_REPORT',f"""# 单种子 DDPGBC 训练证据

正式种子 73501 独立初始化，在 400 个实际不同布局完成 20,000 步真实 PyBullet 交互。平均 {20000/train['training_seconds']:.2f} 步／秒，在线训练 {train['training_seconds']/60:.2f} 分钟，含独立验证和归档 {train['wall_seconds']/60:.2f} 分钟，因上回合仍激活而重建 {train['rebuilds']} 次。短跑种子 73500 单独完成 1,100 步、80 个更新周期并在新进程加载检查点。正式初始权重哈希与短跑不同。

正式 15,200 个更新周期，两池合计各 30,400 次 Actor 含 Q 项更新与 Critic 更新，示范 BC 分支 15,200 次，有效项 {train['counts']['bc_effective']:,} 次。抽查 {len(probes)} 次混合池 Actor 更新，{positive} 次同时具备非零 Q 梯度和参数变化。抽样计数包含重复抽取。混合池取样共 {pool_batch:,} 次，其中示范 {prefill:,}，在线 {pool_batch-prefill:,}。独立示范池取样 {pool_batch:,} 次。两池 HER 重标记分别为 {mixed_her:,} 和 {demo_her:,} 次。

在线原生成功 {train['native_success_steps']:,} 步，{train['stages'].get('success',0)} 个回合曾达标，{train['native_endpoint_episodes']} 个回合末步达标。首次实际抓取、抬升、原生达标的全局步数分别为 {train['first'].get('grasped','无')}、{train['first'].get('lifted','无')}、{train['first'].get('success','无')}。在线成功包含探索动作，独立推理成绩见验证报告。

训练日志记录 {removal_warnings} 条 PyBullet 约束删除警告。原任务释放函数逐个尝试删除从 1 到当前约束编号的约束。训练与评价均按实际物理约束状态计分，并逐回合检查初态。

{stage_counts}

{q}

[训练与验证曲线](figures/training_and_validation.pdf) · [原始训练摘要](logs/seed_73501/summary.json) · [独立验证报告](VALIDATION_REPORT.md)
""")
    write('DEMONSTRATION_REPORT',f"""# 多布局专家示范

按预定序列尝试 {demo['attempted']} 轮，获得 {demo['episodes']} 条合格轨迹，来自 {demo['unique_layouts']} 个实际不同布局，共 {demo['transitions']:,} 个步。验收依次核查闭爪双指接触、固定约束、真实抬升、原生达标与末五步稳定保持。所有实际尝试均保存完整数据。

已使用原仓库 obs、acs、info 格式分别预填混合池和独立示范池。通过预检实际执行 HER 奖励复算、归一化、Actor／Critic 更新和独立模型加载。

[采集清单及哈希](demonstrations/manifest.json) · [所有尝试与物理轨迹](demonstrations/physical_trajectories.json)
""")
    array=episode_arrays(chosen['rows'])
    breakdown=Counter(failure(r) for r in chosen['rows'])
    stats=[]
    field_names=['针初始 X 偏移 mm','针初始 Y 偏移 mm','针初始偏航°','目标 X 偏移 mm','目标 Y 偏移 mm','最终误差 mm']
    for outcome in (1,0):
        subset=array[array[:,6]==outcome]
        if len(subset):
            for idx,label in enumerate(field_names):
                v=subset[:,idx]
                stats.append(['完整' if outcome else '未完整',label,f'{min(v):.2f}',f'{median(v):.2f}',f'{max(v):.2f}'])
    bins=[]
    for j,field in enumerate(field_names[:5]):
        split=[(-float('inf'),0),(0,float('inf'))] if j!=2 else [(-float('inf'),-30),(-30,30),(30,float('inf'))]
        for lo,hi in split:
            portion=array[(array[:,j]>=lo)&(array[:,j]<hi)]
            interval=f'<{hi:g}' if not np.isfinite(lo) else f'≥{lo:g}' if not np.isfinite(hi) else f'{lo:g} 至 {hi:g}'
            bins.append([field,interval,f'{int(portion[:,6].sum())}/{len(portion)}' if len(portion) else '—'])
    last_score=validation[str(points[-1])]['counts'][-1]
    degrade=last_score<max(validation[str(p)]['counts'][-1] for p in points[:-1])
    success_sets=[{r['seed'] for r in strategies[str(p)]['rows'] if r['stages']['stable']} for p in points]
    added=sorted(success_sets[-1]-success_sets[-2])
    dropped=sorted(success_sets[-2]-success_sets[-1])
    formats=lambda seeds:'、'.join(map(str,seeds)) if seeds else '无'
    cases=cases_for(chosen,strategies,best)
    dump(P('evaluation/video_selection.json'),cases)
    case_text='\n'.join(
        f"- 策略 {r['source']}，种子 {r['seed']}，{'完整成功' if r['complete'] else '未完整成功'}，"
        f"最终误差 {r['final_mm']:.2f} mm。首次抓取／抬升／达标为 "
        + '／'.join(f"{r['first'][key]} 步" if r['first'][key] is not None else '未发生'
                    for key in ('grasped','lifted','success')) + '。'
        for r in cases)
    write('FAILURE_ANALYSIS',f"""# 初始布局与操作失败

选中 {best:,} 步检查点。按物理结果和失败阶段对 30 个布局逐一归类。参考对准为诊断指标。

{table(['操作结果','回合数'],list(breakdown.items()))}

{table(['终局','变量','最小','中位','最大'],stats)}

{table(['变量','区间（左闭右开）','完整成功／布局数'],bins)}

针及目标 XY 偏移相对于工作区中心。针坐标为重置后的 PyBullet 基体质心坐标，质心偏置随偏航转动。分箱只做描述，布局各维共同变化，样本数为 30。各检查点的完整保持次数为 {'、'.join(str(validation[str(p)]['counts'][-1]) for p in points)}。{'末次低于前期最佳，表现为保持率后期退化。' if degrade else '末次完整保持率达到此前观察到的水平或以上。'}

从 15,000 步到 20,000 步，新增完整成功 {len(added)} 个布局（{formats(added)}），丢失 {len(dropped)} 个布局（{formats(dropped)}）。最终误差中位数由 {validation['15000']['median_final_mm']:.2f} mm 变为 {validation['20000']['median_final_mm']:.2f} mm。

{case_text}

[逐布局评价](evaluation/validation_layouts.csv) · [布局和偏航分布](figures/layout_and_error.pdf) · [轨迹对照](figures/representative_trajectories.pdf)
""")
    reached=score>=27
    first=max(tally(chosen['rows'])[3:5])
    if reached:
        status='达到初步性能目标（A）'
        next_step='建议冻结配置，再开始三个独立训练种子的正式实验。'
    elif score:
        status='出现完整成功，低于门槛（B）'
        current=validation[str(points[-1])]['counts'][-1]
        previous=validation[str(points[-2])]['counts'][-1]
        if current>previous and not degrade:
            next_step='末两次检查点完整保持继续提升。若需再验证训练预算的影响，建议另立一次同种子诊断，将总预算限定在 30,000 步，复用开发布局与验收规则。当前成绩不足以启动正式多种子验收。'
        else:
            next_step='优先检查验证中主要失败阶段，待明确后期表现变化的原因后再决定是否另立有限预算。当前成绩不足以启动正式多种子验收。'
    elif first or tally(chosen['rows'])[0]:
        status='取得阶段动作，完整成功为零（C）'
        next_step='优先分析抓取、抬升与目标之间的断点及示范覆盖，基于现有证据决定后续有限补充。'
    else:
        status='未观察到有效操作（D）'
        next_step='停止扩大训练规模，复核任务和配置。'
    write('STAGE_ACCEPTANCE',f"""# 阶段 3B 验收

**{status}。** 30 条多布局示范验收通过。正式在线训练为 20,000 步与 400 个实际不同布局。最佳开发检查点为 {best:,} 步，完整保持 {score}/30，原生末步达标 {endpoint}/30，诊断门槛为 27/30。封存组只核对 100 个初始布局。{next_step}

[验证数据](VALIDATION_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md) · [任务物理差异](TASK_CONFIGURATION.md)
""")
    with P('evaluation/validation_layouts.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['policy','seed','layout_hash','needle_x_offset_mm','needle_y_offset_mm','needle_yaw_deg',
                         'goal_x_offset_mm','goal_y_offset_mm','endpoint_mm','complete','native_endpoint','failure_stage'])
        for name,r in strategies.items():
            for row,a in zip(r['rows'],episode_arrays(r['rows'])):
                writer.writerow([name,row['seed'],row['layout']['signature'],*a,row['final_native'],failure(row)])
    plots(eps,updates,strategies,array,chosen)
    dump(P('evaluation/results.json'),dict(best=best,ranking=ranking,score=score,native_endpoint=endpoint,
        late_regression=degrade,gate_met=reached,stage_status=status,by_policy=validation,failure_breakdown=dict(breakdown),
        training=train,demonstration=demo,positive_q_probes=positive,validated_q_probes=len(probes),
        samples=dict(online=pool_batch-prefill,mixed_demo=prefill,dedicated_demo=pool_batch,mixed_her=mixed_her,demo_her=demo_her)))
    print(status,best,score,flush=True)


if __name__=='__main__':
    main()
