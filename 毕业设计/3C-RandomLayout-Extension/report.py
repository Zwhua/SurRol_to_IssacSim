"""Validate the experiment and summarize the budget extension."""
from collections import Counter
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
from statistics import median
import csv
import gzip
import json

import org_adapter
from common import bullet,digest,dump,np,torch
from instrument import episode_summary
from matplotlib import pyplot as plt

OLD=Path('../3B-RandomLayout-DDPGBC')
spec=spec_from_file_location('stage3b_report',OLD/'report.py')
previous=module_from_spec(spec)
spec.loader.exec_module(previous)
load,lines,table,write=previous.load,previous.lines,previous.table,previous.write
tally,failure,episode_arrays,save=previous.tally,previous.failure,previous.episode_arrays,previous.save
points=(5000,10000,15000,20000,25000,30000)
focus=(20000,25000,30000)
folder=Path('logs/seed_73501')
cfg=load('configs/protocol.json')


def model_file(p):
    return Path(f'checkpoints/seed_73501/step_{p:06d}.pt')


def validation(point,layouts):
    filename=Path('evaluation/baseline_initial.json' if point==0 else f'evaluation/seed_73501_{point:06d}.json')
    source=OLD/filename if point<20000 else filename
    data=load(source)
    path=(OLD if point<20000 else Path())/model_file(point)
    assert data['checkpoint_sha256']==digest(path)
    assert data['unique_layouts']==data['trials']==30
    assert [r['seed'] for r in data['rows']]==cfg['validation_seeds']
    for row in data['rows']:
        trace=row['trace']
        assert len(trace)==50 and row['layout']==layouts[str(row['seed'])]
        assert all(v['success']==(v['goal_mm']<5) and v['reward']==int(v['success'])-1 for v in trace)
        assert all(row[k]==v for k,v in episode_summary(trace).items())
    return data


def audit_training(train,eps,updates,dev):
    proof=load('evaluation/prefix_verification.json')
    assert proof['exact'] and proof['verified_development_rollouts']==30
    assert train['online_steps']==30000 and train['unique_training_layouts']==600
    assert len(updates)==train['cycles']==23200 and len(eps)==600
    assert train['counts']['rl_actor']==train['counts']['critic']==46400
    assert train['counts']['bc_actor']==23200
    assert all(ep['initial']==dev['train'][str(ep['seed'])] for ep in eps)
    probes=[r for r in updates if 'rl_parameter_gradient_l2' in r]
    valid_q=[r for r in probes if r['rl_parameter_gradient_l2']>0 and r['online_actor_delta_l2']>0]
    assert len(probes)==len(valid_q) and len(valid_q)>0
    with gzip.open(folder/'physical.jsonl.gz','rt') as f:
        online_steps_success=0
        for i,line in enumerate(f):
            row=json.loads(line)
            assert row['seed']==eps[i]['seed']
            assert len(row['trace'])==50
            assert all(eps[i][k]==v for k,v in episode_summary(row['trace']).items())
            online_steps_success+=sum(s['success'] for s in row['trace'])
        assert i==599 and online_steps_success==train['native_success_steps']
    with np.load(folder/'online_replay.npz',allow_pickle=False) as replay:
        hit=np.linalg.norm(replay['ag_next']-replay['g'],axis=1)<.025
        assert len(hit)==30000 and np.array_equal(hit,replay['native_success'][:,0])
        assert np.array_equal(replay['r'][:,0],hit.astype(int)-1)
        assert int(hit.sum())==online_steps_success
        assert np.array_equal(np.flatnonzero(replay['dones']),np.arange(49,30000,50))
        with np.load('demonstrations/oracle_numeric_transitions.npz',allow_pickle=False) as demonstrations:
            demo=dict(r=demonstrations['native_reward'].reshape(-1,1),
                    ag_next=demonstrations['achieved_goal'][:,1:].reshape(-1,3),g=demonstrations['desired_goal'][:,1:].reshape(-1,3))
        joint={k:np.concatenate([demo[k],replay[k]]) for k in demo}
    with np.load(folder/'optimization_draws.npz',allow_pickle=False) as f:
        mixed,expert=f['draws'].transpose(1,0,2,3)
        assert mixed.shape==expert.shape==(23200,128,5)
        previous.verify_draws(mixed,np.array([r['step']//50+30 for r in updates]),joint,.025)
        previous.verify_draws(expert,np.full(23200,30),demo,.025)
    snapshots={}
    for point in points:
        path=model_file(point)
        ckpt=torch.load(str(path),map_location='cpu',weights_only=True)
        assert ckpt['environment_steps']==point
        assert all(torch.isfinite(t).all() for t in ckpt['model'].values())
        assert all(torch.isfinite(n['mean']).all() and torch.isfinite(n['std']).all() and (n['std']>0).all()
                  for n in ckpt['normalizers'].values())
        if point>20000:
            statepath=path.with_suffix('.training.pt')
            state=torch.load(str(statepath),map_location='cpu',weights_only=False)
            assert state['checkpoint_sha256']==digest(path) and state['step']==point
            assert state['next_reset_seed']==735010000+point//50
            assert state['pools']['mixed']['current_size']==point//50+30
            assert state['pools']['demo']['current_size']==30
            assert len(state['online']['r'])==point
            for opt in ('actor_optimizer','critic_optimizer'):
                assert all(int(v['step'])==2*state['update_cycles'] for v in state[opt]['state'].values())
            snapshots[str(point)]=dict(inference_sha256=digest(path),training_sha256=digest(statepath),
                                      optimizer_steps=state['update_cycles']*2)
    return len(valid_q),snapshots


def moving(ax, records,key,width,color):
    a=np.asarray([r[key] for r in records])
    avg=np.convolve(a,np.ones(width)/width,mode='valid')
    ax.plot([r['step'] for r in records][width-1:],avg,lw=1.3,color=color,label=key.replace('_',' '))


def plots(eps,updates,data):
    colors=('#176985','#a66431','#008779')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(9.2,6),layout='constrained')
    moving(axs[0,0],eps,'episode_return',20,colors[0])
    axs[0,0].set(title='Online original task return',ylabel='20-episode mean')
    moving(axs[0,1],updates,'mixed_actor_loss',400,colors[1])
    moving(axs[0,1],updates,'mixed_critic_loss',400,colors[0])
    axs[0,1].legend()
    axs[0,1].set(title='Mixed-pool losses')
    moving(axs[1,0],updates,'bc_loss',400,colors[2])
    axs[1,0].set(title='Demonstration BC loss')
    for k,text,color,style in [(6,'Complete hold',colors[0],'-'),(5,'Native endpoint',colors[1],'--')]:
        axs[1,1].plot((0,*points),[tally(data[p]['rows'])[k] for p in (0,*points)],
                      style,marker='o',color=color,label=text)
    axs[1,1].axhline(27,ls=':',color='gray',label='Diagnostic threshold')
    axs[1,1].set(title='Frozen development rollouts',ylim=(0,31),ylabel='Layouts out of 30')
    axs[1,1].legend()
    for ax in axs.flat:
        ax.axvline(20000,ls=':',c='#666666',alpha=.65)
        ax.set(xlim=(0,30300),xlabel='Online interaction steps')
        ax.grid(alpha=.18)
    save(fig,'learning_curve_0_to_30000')
    fig,ax=plt.subplots(figsize=(9,3.9),layout='constrained')
    a=np.asarray([tally(data[p]['rows']) for p in focus])
    image=ax.imshow(a,vmin=0,vmax=30,cmap='YlGnBu',aspect='auto')
    ax.set(xticks=range(7),xticklabels=[s.replace(' ','\n') for s in previous.labels],
           yticks=range(3),yticklabels=[f'{p:,} steps' for p in focus])
    for i,j in np.ndindex(a.shape):
        ax.text(j,i,a[i,j],ha='center',va='center',color='white' if a[i,j]>18 else '#112033')
    fig.colorbar(image,label='Layouts out of 30')
    save(fig,'stage_comparison')
    fig,axs=plt.subplots(3,3,figsize=(11,8),layout='constrained')
    for i,p in enumerate(focus):
        a=episode_arrays(data[p]['rows'])
        for passed,color,marker,label in [(0,'#a66431','x','Incomplete'),(1,'#008779','o','Complete')]:
            b=a[a[:,6]==passed]
            for j,(x,y) in enumerate(((0,1),(2,5),(3,4))):
                axs[i,j].scatter(b[:,x],b[:,y],c=color,marker=marker,label=label,s=22)
        axs[i,0].set(ylabel=f'{p:,} steps\nNeedle CoM Y (mm)',xlabel='Needle CoM X (mm)')
        axs[i,1].set(xlabel='Initial needle yaw (deg)',ylabel='Endpoint error (mm)')
        axs[i,1].axvline(30,ls=':',lw=1,c='gray')
        axs[i,2].set(xlabel='Goal X (mm)',ylabel='Goal Y (mm)')
    axs[0,0].legend()
    for ax in axs.flat: ax.grid(alpha=.18)
    save(fig,'layout_success_distribution')


def report(train,eps,updates,data,snapshots,q_count):
    ranking=sorted(points,key=lambda p:(-tally(data[p]['rows'])[-1],-data[p]['final_native'],data[p]['median_final_mm'],p))
    best=ranking[0]
    scores={p:tally(data[p]['rows'])[-1] for p in points}
    old=scores[20000]
    new=max(scores[p] for p in focus[1:])
    status='A' if scores[best]>=27 else 'B' if new>old else 'C'
    compared=[]
    for p in (0,*points):
        d=data[p]
        first=[r['first']['success'] for r in d['rows'] if r['first']['success'] is not None]
        compared.append([f'{p:,}',*tally(d['rows']),f"{d['median_final_mm']:.2f}",f'{median(first):g}' if first else '—'])
    header=['环境步','接近','对准','闭爪双指','约束','抬升','原生末步','完整保持','误差中位数 mm','首次达标中位步']
    comparison=table(header,compared)
    write('CHECKPOINT_COMPARISON',f"""# 六个检查点对比

每项次数的分母为 30。前 15,000 步的数据来自 3B 对相同模型和归一化的独立推理，复跑时逐张量核对一致。20,000 步也重新独立推理，逐布局结果和物理轨迹与 3B 逐步一致。25,000 及 30,000 步使用新增检查点独立运行原开发布局。

{comparison}

{best:,} 步检查点按预先锁定的规则胜出。排序为 {'、'.join(f'{p:,}' for p in ranking)}。首次达标中位步只在曾达标布局中统计。

[学习曲线](figures/learning_curve_0_to_30000.pdf) · [阶段对比](figures/stage_comparison.pdf) · [前缀复核](evaluation/prefix_verification.json)
""")
    write('VALIDATION_REPORT',f"""# 独立开发验证

新增两个检查点各运行 30 个相同的原开发场景。对照组为原 20,000 步检查点，已独立复跑。布局初态、目标、轨迹逐轮核对。冻结网络和归一化并停止探索噪声。完整保持需真实约束、抬升及末五步物理条件。封存布局仅用于哈希排重。

{table(header,compared[-3:])}

[逐布局结果](evaluation/validation_layouts.csv) · [25,000 步逐步记录](evaluation/seed_73501_025000.json) · [30,000 步逐步记录](evaluation/seed_73501_030000.json)
""")
    losses=table(['交互区间','在线回合完整成功','回报均值','混合 Actor 损失','混合 Critic 损失','BC 损失'],
          [[f'{p-5000:,}–{p:,}',sum(r['stages']['stable'] for r in eps if p-5000<r['step']<=p),
            f"{np.mean([r['episode_return'] for r in eps if p-5000<r['step']<=p]):.2f}",
            *[f"{np.mean([r[k] for r in updates if p-5000<r['step']<=p]):.5f}" for k in ('mixed_actor_loss','mixed_critic_loss','bc_loss')]]
            for p in points])
    incremental=updates[15200:]
    original=load(OLD/'logs/seed_73501/summary.json')
    bc=train['counts']['bc_effective']-original['counts']['bc_effective']
    write('TRAINING_REPORT',f"""# 同种子复跑与追加训练证据

一次完整运行使用 30,000 个真实在线交互步及 600 个实际不同训练布局。原 20,000 步和原 400 个布局经前缀一致性核查。之后新增 10,000 步与 200 个实际不同布局。前缀模型、20,000 条转移、400 段物理轨迹、15,200 个更新周期、两池采样与归一化样本均一致。20,000 步的 30 个冻结验证回合也完全一致。

新增区间完成 {len(incremental):,} 个更新周期，Actor 含 Q 项和 Critic 各更新 16,000 次。BC 分支增加 8,000 次，其中 {bc:,} 次有效。全程 Actor／Critic 各 46,400 次。抽查 {q_count} 次混合池 Q 梯度和实际 Actor 参数变化，均非零。全程平均 {30000/train['training_seconds']:.2f} 在线步／秒，含评价和归档 {train['wall_seconds']/60:.2f} 分钟，环境重建 {train['rebuilds']} 次。追加区间在线原生达标 {train['native_success_steps']-original['native_success_steps']:,} 步。

{losses}

[初始与历史检查点复核](evaluation/prefix_verification.json) · [训练原始摘要](logs/seed_73501/summary.json) · [训练状态档案哈希](evaluation/checkpoint_states.json)
""")
    sets={p:{r['seed'] for r in data[p]['rows'] if r['stages']['stable']} for p in focus}
    shifts=[]
    for a,b in ((20000,25000),(25000,30000),(20000,30000)):
        added=sorted(sets[b]-sets[a])
        lost=sorted(sets[a]-sets[b])
        shifts.append([f'{a:,} → {b:,}','、'.join(map(str,added)) or '无','、'.join(map(str,lost)) or '无'])
    reasons={p:Counter(failure(r) for r in data[p]['rows']) for p in focus}
    phase_table=table(['阶段',*[f'{p:,}' for p in focus]],[[key,*[reasons[p][key] for p in focus]]
                      for key in dict.fromkeys(key for p in focus for key in reasons[p])])
    by_bin=[]
    for j,name in enumerate(('针质心 X mm','针质心 Y mm','针偏航 °','目标 X mm','目标 Y mm')):
        limits=((-np.inf,-30),(-30,30),(30,np.inf)) if j==2 else ((-np.inf,0),(0,np.inf))
        for low,high in limits:
            region=f'<{high:g}' if not np.isfinite(low) else f'≥{low:g}' if not np.isfinite(high) else f'{low:g} 至 <{high:g}'
            entries=[]
            for p in focus:
                a=episode_arrays(data[p]['rows'])
                cut=a[(a[:,j]>=low)&(a[:,j]<high)]
                entries.append(f'{int(cut[:,6].sum())}/{len(cut)}')
            by_bin.append([name,region,*entries])
    positive=next(row[2:] for row in by_bin if row[:2]==['针偏航 °','≥30'])
    positive_phases=[]
    for p in focus:
        rows=data[p]['rows']
        yaw=episode_arrays(rows)[:,2]
        selected=[r for r,angle in zip(rows,yaw) if angle>=30]
        counts=tally(selected)
        positive_phases.append([f'{p:,}',*[f'{counts[i]}/{len(selected)}' for i in (2,3,4,5,6)]])
    warnings=Path('logs/train.log').read_text().count('removeConstraint failed')
    val_warnings={str(p):(folder/f'eval_{p:06d}.log').read_text().count('removeConstraint failed') for p in focus}
    write('FAILURE_ANALYSIS',f"""# 失败阶段、布局变化与约束警告

末步结果与完整保持按原任务核对。依据动作、指尖接触与 PyBullet 实际固定约束分类。

{phase_table}

{table(['检查点变化','新增成功种子','失去成功种子'],shifts)}

{table(['布局变量','区间',*[f'{p:,}' for p in focus]],by_bin)}

针 XY 为复位后质心位置相对工作区中心的偏移。以上沿用 3B 分箱，各布局维度共同变化。三个检查点的大正偏航组成绩依次为 {'、'.join(positive)}。末次检查点{'低于追加期间最高保持成绩' if scores[30000]<max(scores[p] for p in focus) else '达到或超过追加期间此前保持成绩'}。

{table(['偏航 ≥30°','闭爪双指','建立约束','抬升','原生末步','完整保持'],positive_phases)}

训练产生 {warnings} 条约束删除警告。三个独立验证进程分别为 {'、'.join(str(n) for n in val_warnings.values())} 条。仓库释放函数逐个尝试从 1 删除到当前抓取约束编号。评估每回合检查初态，并对每步仍记录的实际约束查询 PyBullet 约束及其物体和链接。原生达标、抬升与末五步保持均从记录复算，全部检查通过。日志不足以独立识别每条底层警告的具体约束编号。

[布局分布](figures/layout_success_distribution.pdf) · [代表轨迹](figures/representative_trajectories.pdf)
""")
    recommendation={
        'A':'已达到 27/30 的开发诊断门槛，建议冻结有效配置，再另行开展三个新种子和独立封存测试。',
        'B':'追加预算带来完整成功提升，仍低于 27/30。建议结束新增算法训练。有论文独立评价需要时，可另行冻结模型后开展描述性封存终测。',
        'C':'追加预算未提高最佳完整成功次数。建议结束新增算法训练，保留最佳开发布局模型。若需要描述性封存终测，应另行冻结协议。'
    }[status]
    write('FINAL_DECISION',f"""# 阶段 3C 决策

**情况 {status}。** 追加阶段 25,000 与 30,000 步分别取得 {scores[25000]}/30 和 {scores[30000]}/30 的完整稳定成功。六个检查点中，{best:,} 步模型排名第一，达到 {scores[best]}/30。3B 检查点没有完整可恢复状态。本轮以同配置同种子从零复跑，通过前 20,000 步精确核查后继续 10,000 步。封存组学习策略执行次数为零。

{recommendation}

[前缀恢复核查](RESUME_AUDIT.md) · [完整成绩](CHECKPOINT_COMPARISON.md) · [全部成果](README.md)
""")
    cases=[]
    for p in dict.fromkeys([best,30000]):
        for success in (True,False):
            candidates=[r for r in data[p]['rows'] if r['stages']['stable']==success]
            if candidates:
                center=median(r['final_mm'] for r in candidates)
                row=min(candidates,key=lambda r:abs(r['final_mm']-center))
                cases.append(dict(point=p,seed=row['seed'],complete=success,final_mm=row['final_mm']))
    high_yaw={}
    for p in focus[1:]:
        rows=data[p]['rows']
        high_yaw[p]=[r for r,a in zip(rows,episode_arrays(rows)) if a[2]>=30 and r['stages']['stable']]
    point=max(high_yaw,key=lambda p:len(high_yaw[p]))
    if high_yaw[point] and not any(
            c['point']==point and c['seed'] in {r['seed'] for r in high_yaw[point]} for c in cases):
        row=min(high_yaw[point],key=lambda r:r['final_mm'])
        cases.append(dict(point=point,seed=row['seed'],complete=True,final_mm=row['final_mm']))
    dump(Path('evaluation/video_selection.json'),cases)
    dump(Path('evaluation/checkpoint_states.json'),snapshots)
    dump(Path('evaluation/results.json'),dict(best=best,ranking=ranking,status=status,scores=scores,
        positive_yaw_success=positive,full_resume=False,prefix_exact=True,added_steps=10000,
        actor_q_added=16000,critic_added=16000,reasons={p:dict(r) for p,r in reasons.items()},shifts=shifts,
        warning_counts=dict(training=warnings,validation=val_warnings),training=train))
    with Path('evaluation/validation_layouts.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['step','seed','layout_hash','needle_x_mm','needle_y_mm','needle_yaw_deg','goal_x_mm',
                    'goal_y_mm','final_mm','complete','native_endpoint','failure_stage'])
        for p in (0,*points):
            for row,v in zip(data[p]['rows'],episode_arrays(data[p]['rows'])):
                w.writerow([p,row['seed'],row['layout']['signature'],*v,row['final_native'],failure(row)])
    print(f'3C condition {status}, best {best}, full holds {scores}',flush=True)


def main():
    for name,h in load('configs/locked_sha256.json').items():assert digest(Path(name))==h,name
    for name,h in load(OLD/'configs/locked_sha256.json').items():assert digest(OLD/name)==h,name
    dev=load('configs/development_layouts.json')
    train=load(folder/'summary.json')
    eps,updates=lines(folder/'episodes.jsonl'),lines(folder/'updates.jsonl')
    q_count,snapshots=audit_training(train,eps,updates,dev)
    data={p:validation(p,dev['validation']) for p in (0,*points)}
    plots(eps,updates,data)
    report(train,eps,updates,data,snapshots,q_count)


if __name__=='__main__':
    main()
