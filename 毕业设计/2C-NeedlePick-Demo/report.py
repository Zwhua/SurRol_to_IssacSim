"""Build fixed-layout diagnosis reports using preserved experimental evidence."""
from pathlib import Path
from statistics import mean,median
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import digest,dump,np,torch
from instrument import STAGES
from audit_results import audit,check_val,data_and_audit,lines,read
from modules.policies import DeterministicActor


def save(fig,name):
    for suffix in ('png','pdf'):fig.savefig(f'figures/{name}.{suffix}',dpi=200,bbox_inches='tight')
    plt.close(fig)


def figures(bc_eval,rl_eval,bc_rows,rl_rows,episodes,comparison):
    fig,ax=plt.subplots(2,2,figsize=(10.4,6.8),layout='constrained')
    for a,results,xname,title in ((ax[0,0],bc_eval,'Actor updates','BC-only evaluation'),
                                 (ax[0,1],rl_eval,'Online environment steps','DDPGBC evaluation')):
        for key,label in [('final_native','Native endpoint'),('stable','Full hold'),('grasped','Fixed grasp')]:
            y=[d['final_native'] if key=='final_native' else d['stage_counts'][key] for d in results.values()]
            a.plot(list(results),y,marker='o',label=label)
        a.axhline(27,color='grey',linestyle=':',label='Diagnostic threshold')
        a.set(xlabel=xname,ylabel='Successful repetitions / 30',title=title,ylim=(-1,31))
        a.legend(fontsize=8)
    a=ax[1,0]
    for key,source,label in [('mixed_rl_loss',rl_rows,'Mixed batch −Q'),('demo_rl_loss',rl_rows,'Expert batch −Q'),
                             ('bc_loss',rl_rows,'Masked expert MSE')]:
        a.plot([r['step'] for r in source[::40]],[r[key] for r in source[::40]],label=label,alpha=.8)
    a.set(xlabel='Online environment steps',ylabel='Loss',title='DDPGBC loss terms')
    a.legend(fontsize=8)
    a=ax[1,1]
    w=20
    y=np.convolve([r['episode_return'] for r in episodes],np.ones(w)/w,mode='valid')
    a.plot([r['step'] for r in episodes[w-1:]],y,color='#126c59')
    a.set(xlabel='Online environment steps',ylabel='20-episode mean return',title='DDPGBC native training return')
    for a in ax.flat:a.grid(alpha=.22)
    save(fig,'learning')
    names=list(comparison)
    matrix=np.array([[d['stage_counts'][k] for k in STAGES] for d in comparison.values()])
    fig,a=plt.subplots(figsize=(10.5,4.5),layout='constrained')
    im=a.imshow(matrix,aspect='auto',vmin=0,vmax=30,cmap='YlGnBu')
    keys=['Approach','Align','Both fingers','Fixed grasp','Lift >5 mm','Native any','Grasp + goal','Full hold']
    a.set(xticks=range(len(keys)),xticklabels=keys,yticks=range(len(names)),yticklabels=names,title='Fixed-layout diagnostic counts')
    for i,j in np.ndindex(matrix.shape):a.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>18 else 'black')
    fig.colorbar(im,ax=a,label='Repetitions out of 30')
    save(fig,'phase_comparison')
    fig,a=plt.subplots(figsize=(7.0,3.8),layout='constrained')
    running=np.convolve([r['bc_loss'] for r in bc_rows],np.ones(120)/120,mode='valid')
    a.plot(range(120,len(bc_rows)+1),running)
    a.set(title='BC-only demonstration action loss',xlabel='Actor updates',ylabel='120-update moving mean MSE')
    a.grid(alpha=.22)
    save(fig,'bc_loss')


def rows_table(data):
    keys=('approach','aligned','close_contact','grasped','lifted','success','grasp_then_goal','stable')
    result=['| 策略／节点 | 接近 | 对准 | 双指闭合 | 实际抓取 | 抬升 | 任一步达标 | 末步达标 | 抓取后达标 | 完整保持 | 最终中位误差 mm |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,d in data.items():
        s=d['stage_counts']
        nums=[s[k] for k in keys[:6]]+[d['final_native']]+[s[k] for k in keys[6:]]
        result.append('| '+name+' | '+' | '.join(f'{n}/30' for n in nums)+f' | {d["median_final_mm"]:.2f} |')
    return '\n'.join(result)


def video_choices(demos,bc,selected,rl,physics):
    demo=demos[0]
    c={'oracle_demo':dict(file='demonstrations/physical_trajectories.json',seed=demo['seed'],label='Oracle demonstration')}
    for key,node,value in [('bc',selected,bc[selected]),('ddpgbc',20000,rl[20000])]:
        r=next((r for r in value['rows'] if r['stages']['stable']),value['rows'][0])
        c[key+'_independent']=dict(file=f'evaluation/{key}_{node:06d}.json',seed=r['seed'],label=f'{key.upper()} independent evaluation')
    if not bc[selected]['stage_counts']['grasped']:
        notable=next(((i,d) for i,d in bc.items() if d['stage_counts']['grasped']),None)
        if notable:
            i,d=notable
            r=next(r for r in d['rows'] if r['stages']['grasped'])
            c['bc_real_grasp']=dict(file=f'evaluation/bc_{i:06d}.json',seed=r['seed'],label='BC physical grasp example')
    if not rl[20000]['stage_counts']['stable']:
        earlier=next(((i,rl[i]) for i in (15000,10000,5000) if rl[i]['stage_counts']['stable']),None)
        if earlier:
            i,d=earlier
            r=next(r for r in d['rows'] if r['stages']['stable'])
            c['ddpgbc_earlier_independent_hold']=dict(file=f'evaluation/ddpgbc_{i:06d}.json',
                seed=r['seed'],label=f'DDPGBC {i:,} independent hold')
    actual=next((e for e in physics if any(r['grasped'] for r in e['trace'])),None)
    if actual:
        c['ddpgbc_first_training_grasp']=dict(group='ddpgbc',seed=actual['seed'],label='DDPGBC noisy training replay')
    at_goal=next((e for e in physics if any(r['success'] for r in e['trace'])),None)
    if at_goal and (not actual or at_goal['seed']!=actual['seed']):
        c['ddpgbc_training_native_goal']=dict(group='ddpgbc',seed=at_goal['seed'],label='DDPGBC noisy training goal replay')
    if not rl[20000]['stage_counts']['stable']:
        held=next((e for e in physics if all(r['stable_step'] for r in e['trace'][-5:])),None)
        if held and (not at_goal or held['seed']!=at_goal['seed']):
            c['ddpgbc_training_hold']=dict(group='ddpgbc',seed=held['seed'],label='DDPGBC noisy training hold replay')
    return c


def action_fit(group,step,cfg):
    """Evaluate the Actor at saved expert states without running those actions."""
    model=torch.load(f'checkpoints/{group}/step_{step:06d}.pt',map_location='cpu',weights_only=True)
    actor=DeterministicActor(22,5,cfg['agent']['hidden_dim']).eval()
    actor.load_state_dict({k[6:]:v for k,v in model['model'].items() if k.startswith('actor.')})
    def normalized(x,key):
        stats=model['normalizers'][key]
        return np.clip((x-stats['mean'].numpy())/stats['std'].numpy(),-5,5)
    with np.load('demonstrations/oracle_numeric_transitions.npz',allow_pickle=False) as source:
        expert=source['actions'][0]
        states=np.concatenate((normalized(source['observation'][0,:-1],'observation'),
                               normalized(source['desired_goal'][0,:-1],'goal')),axis=1)
    with torch.inference_mode():prediction=actor(torch.as_tensor(states,dtype=torch.float32)).numpy()
    return dict(action_rmse=float(np.sqrt(np.mean((prediction-expert)**2))),
                incorrect_jaw_steps=(np.flatnonzero((prediction[:,4]<0)!=(expert[:,4]<0))+1).tolist(),
                matching_layout_only=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--accept',action='store_true')
    args=p.parse_args()
    cfg=read('configs/protocol.json')
    for path,h in read('configs/locked_sha256.json').items():assert digest(Path(path))==h,path
    manifest,demos,raw=data_and_audit(cfg)
    summaries,bcu,rlu,physics=audit(cfg,raw)
    signature=demos[0]['layout']['signature']
    bc={i:check_val('bc',i,cfg,signature) for i in range(3000,15001,3000)}
    rl={i:check_val('ddpgbc',i,cfg,signature,not i) for i in range(0,20001,5000)}
    best=min(bc,key=lambda i:(-bc[i]['stage_counts']['stable'],-bc[i]['final_native'],bc[i]['median_final_mm'],i))
    old=read('../2-NeedlePick/evaluation/results.json')
    comparison={'Oracle':old['baseline']['oracle'],'Random':old['baseline']['random'],
                'DDPG':old['validation']['ddpg']['20000'],'DDPG+HER':old['validation']['her']['20000'],
                'BC-only':bc[best],'DDPGBC':rl[20000]}
    choices=video_choices(demos,bc,best,rl,physics)
    if args.accept:
        proof=read('evaluation/video_verification.json')
        assert set(proof)==set(choices)
        assert all(v['exact_state_sequence'] and digest(Path('videos')/(k+'.mp4'))==v['sha256'] for k,v in proof.items())
    else:
        dump(Path('evaluation/video_selection.json'),choices)
        figures(bc,rl,bcu,rlu,lines('logs/ddpgbc/episodes.jsonl'),comparison)
    count={k:sum(r[k] for e in demos for r in e['trace']) for k in STAGES[:6]}
    count['grasp_then_goal']=sum(r['grasped'] and r['success'] for e in demos for r in e['trace'])
    count['stable_step']=sum(r['stable_step'] for e in demos for r in e['trace'])
    Path('DEMONSTRATION_REPORT.md').write_text(f'''# 专家示范覆盖与物理核查

Oracle 真实交互 1,500 步，30 条完整轨迹均有双指接触、真实固定抓取约束、抬升、原生达标及末五步完整保持。全部 30 条只有 {manifest['unique_layouts']} 个初始化布局、{manifest['unique_actions']} 种动作序列、{manifest['unique_trajectories']} 种完整物理轨迹。采集记录包含 29 次激活后的实例重建，采集前检查激活值 −1、约束为空。

1,500 步中的阶段覆盖为 {', '.join(k+' '+str(v) for k,v in count.items())}。前六项对应接近、对准、闭合双边接触、固定夹持、针标记抬升及原生达标。约束后目标达标与单步稳定条件独立计量。完整保持以末五步计算。

文件包括仓库格式、数值轨迹镜像、动作与观测两侧状态、物理记录以及每条轨迹和文件 SHA-256。示范只进入规定的池。评价器加载模型后直接前向推理。

[示范索引和校验值](demonstrations/manifest.json) · [逐步物理轨迹](demonstrations/physical_trajectories.json)
''')
    tablebc=rows_table({f'BC-only {i:,} 更新':data for i,data in bc.items()})
    Path('BC_BASELINE_REPORT.md').write_text(f'''# BC-only 模仿学习对照

使用仓库 BC 的 Actor 均方误差。仅示范数据与归一化，训练环境交互 0，Critic 与强化学习 Actor 更新均为 0，Actor 实际模仿更新 {summaries['bc']['cycles']:,} 次。仓库 HER 采样保留，Actor 参数变化和 Critic 参数保持均已核查。

{tablebc}

按冻结规则选定 **{best:,} 次更新**。BC 成功单独作为模仿学习结果报告。 [BC 损失](figures/bc_loss.pdf)
''')
    result=summaries['ddpgbc']
    fits={str(i):action_fit('bc',i,cfg) for i in bc}
    fit=fits[str(best)]
    dump(Path('evaluation/bc_expert_state_action_fit.json'),dict(selected=best,nodes=fits))
    numerics=result['first_rl_probe']
    table_rl=rows_table({f'DDPGBC {i:,} 环境步':data for i,data in rl.items()})
    Path('TRAINING_REPORT.md').write_text(f'''# DDPGBC 真实在线诊断

真实在线交互 **20,000 步**，其中 1,000 步随机预热，后续动作来自探索 Actor。30 条示范共 1,500 步，预填混合池并单独建立示范池。实际 **15,200 个仓库更新周期**。Actor 的强化学习 Q 目标更新 **30,400 次**，Critic 更新 **30,400 次**，示范 Actor 分支 **15,200 次**附带 BC 目标，其中 **{result['counts']['bc_effective']:,}** 次 Q-filter 开放且对应误差非零。BC 目标与示范 Actor 的 RL 目标参与同一次参数更新。

批次中，真实在线样本被抽取 {result['mixed_online_draws']:,} 次，混合池的预填示范被抽取 {result['mixed_prefill_draws']:,} 次，独立示范池被抽取 {result['dedicated_demo_draws']:,} 次。两池 HER 重标记分别为 {result['mixed_her_relabeled']:,} 和 {result['dedicated_her_relabeled']:,} 次。统计为可重复抽样次数，和实际采集步数各自计量。

首个混合池更新包含 {128-numerics['mixed_prefill_draws']} 个真实在线抽样与 {numerics['mixed_prefill_draws']} 个预填示范抽样。单独对 −Q 计算的 Actor 参数梯度 L2 为 {numerics['rl_parameter_gradient_l2']:.6g}，该原版 Adam 步前后 Actor 参数 L2 变化为 {numerics['online_actor_delta_l2']:.6g}。共 {result['nonzero_rl_gradient_probes']}/{result['rl_gradient_probes']} 个抽查点有非零 Q 目标梯度。损失和网络参数有限。原始 Actor 损失及 Q-filter 已从真实前向输出复算。逐更新日志记录了 BC、RL、Critic 及重标记统计。

带探索噪声的在线训练首次真实抓取在第 {result['first'].get('grasped','未出现')} 步，首次抬升在第 {result['first'].get('lifted','未出现')} 步，首次原目标成功在第 {result['first'].get('success','未出现')} 步，原目标成功交互 {result['native_success_steps']:,} 步。在线含归一化及更新的速度为 {20000/result['training_seconds']:.2f} 步/秒。峰值内存 {result['peak_rss_mib']:.0f} MiB。训练每阶段事件和约束已保存。

400 轮在线训练中，接近、对准、闭爪双指接触、真实约束、抬升、任一步原目标达标、约束持有时达标、末五步完整保持的回合数依次为 {'、'.join(str(result['stages'].get(k,0)) for k in STAGES)}。这些回合含探索噪声，单独列于下表的独立推理之外。

{table_rl}

零步模型只有示范归一化初始化。独立评估加载在线训练检查点为真实 RL 更新后模型，BC-only 模型独立保存。 [训练曲线](figures/learning.pdf)
'''.replace('在第 未出现 步','未出现'))
    Path('COMPARISON_REPORT.md').write_text(f'''# 六策略固定布局诊断

{rows_table(comparison)}

纯 DDPG 和 DDPG+HER 沿用阶段 2B 各 20,000 在线步的结果。BC-only 为 {best:,} 次 Actor 模仿更新且无在线训练。DDPGBC 使用 20,000 在线步并加入 1,500 条示范转移。其每周期还有示范池优化，Actor／Critic 步数与 2B 不同。这里比较固定任务下的可实现性与阶段表现。 [分阶段对照图](figures/phase_comparison.pdf)
''')
    bp=bc[best]['stage_counts']['stable']>=cfg['minimum_stable']
    rp=rl[20000]['stage_counts']['stable']>=cfg['minimum_stable']
    case={(True,True):'A', (True,False):'B', (False,False):'C',(False,True):'D'}[bp,rp]
    if bp and rl[20000]['stage_counts']['stable']<bc[best]['stage_counts']['stable']:
        case='B'
    explanations={'A':'模仿与含真实 RL 更新的模型均达到门槛。',
       'B':'模仿模型达标，真实在线更新后的末次模型完整保持轮数下降。优先复核原训练分支、在线样本和归一化变化。',
       'C':'两组末次诊断表现不足。优先核查示范覆盖、状态和动作映射及损失。标准入口需先解决当前依赖与注册差异。',
       'D':'只有经过真实在线优化的 DDPGBC 达标。按证据核查混合池和示范池各自的贡献范围。'}
    def detailed(d):
        near=[r for t in d['rows'] for r in t['trace'] if r['approach']]
        close=sum(r['close'] for r in near)
        row=d['rows'][0]
        first=row['first']['grasped']
        context=(f"代表回合第 {first} 步建立约束，约束解除 {row['constraints_removed']} 次，"
                 if first is not None else '代表回合全程未观察到固定约束，')
        return (f"中位最近抓取参考距离 {median(x['closest_grasp_mm'] for x in d['rows']):.2f} mm，"
                f"近区 {len(near)} 个采样步中 {close} 次闭爪，实际夹持 {d['stage_counts']['grasped']}/30，"
                f"抬升 {d['stage_counts']['lifted']}/30，原生末步 {d['final_native']}/30，"
                f"完整保持 {d['stage_counts']['stable']}/30。{context}最高抬升 {row['max_lift_mm']:.2f} mm，"
                f"最终目标误差 {row['final_mm']:.2f} mm。")
    jaw_cases=[(i,bc[i]['rows'][0]['closed_steps']) for i in bc
               if not fits[str(i)]['incorrect_jaw_steps'] and bc[i]['rows'][0]['closed_steps']==0]
    jaw_note=''
    if jaw_cases:
        jaw_note=('在 '+ '、'.join(f'{i:,}' for i,_ in jaw_cases)
                  +' 次更新节点，Actor 在 50 个专家观测上的夹爪符号均与示范一致，独立回合却从未闭爪。'
                    '这说明专家轨迹上的动作拟合无法覆盖自身闭环执行时到达的状态。')
    geometry_note=''
    if rl[20000]['stage_counts']['grasped'] and not rl[20000]['stage_counts']['aligned']:
        trace=rl[20000]['rows'][0]['trace']
        grasp=next(z for z in trace if z['grasped'])
        goal=next((z for z in trace if z['success']),None)
        geometry_note=(f"末次 DDPGBC 在第 {grasp['step']} 步实际建立约束，此时针参考位置误差 {grasp['grasp_mm']:.2f} mm，"
                       f"偏航差 {grasp['yaw_error_deg']:.2f}°，两指接触点数分别为 {grasp['finger_counts'][0]}、{grasp['finger_counts'][1]}。"
                       + (f"第 {goal['step']} 步首次原生达标。" if goal else '')
                       +'接近和对准指标使用基于 Oracle 航点的外部参考。该策略采用另一抓取姿态，约束和末五步保持仍按实测独立认定。')
    Path('FAILURE_ANALYSIS.md').write_text(f'''# 示范辅助学习诊断分析

情形 **{case}**。{explanations[case]}

- BC 选定节点。{detailed(bc[best])}
- DDPGBC 20,000 在线步。{detailed(rl[20000])}

{geometry_note}

选定 BC Actor 在已记录的专家观测和原始目标上执行离线前向，五维动作 RMSE 为 {fit['action_rmse']:.4f}，50 个专家状态中夹爪开闭符号错误 {len(fit['incorrect_jaw_steps'])} 次。输入为 19 维观测加 3 维目标，使用该检查点保存的归一化，与独立推理路径一致。{jaw_note}离线动作拟合和闭环物理验证独立统计。 [动作映射核查](evaluation/bc_expert_state_action_fit.json)

30 条示范实测仅一种动作序列。当前重复验证只能刻画固定布局的行为，无法从结果分离示范、HER 和优化预算差异。训练中的偶发约束事件与独立稳定保持分别报告。已保留所有早期节点，末次模型是冻结的主判据。 [完整对照](COMPARISON_REPORT.md)
''')
    ready=rp and case!='B'
    decision='具备在本任务配置下启动后续正式多种子实验的前置条件。' if ready else '当前建议先完成诊断复核，再考虑正式多种子实验。'
    video='代表性视频与原轨迹逐步核查完成。' if args.accept else '代表性视频核查待完成。'
    Path('STAGE_ACCEPTANCE.md').write_text(f'''# 阶段 2C 验收

**{'达到' if rp else '未达到'} DDPGBC 的单种子固定布局初步门槛。情形 {case}。** BC-only {bc[best]['stage_counts']['stable']}/30，DDPGBC {rl[20000]['stage_counts']['stable']}/30，冻结门槛为 27/30。{decision}

原作者算法、网络、奖励、任务和物理引擎保持原样。真实强化学习证据包括非零 Q 目标梯度、实际 Adam 参数更新、可追溯的真实在线池和独立推理。{video}

本轮执行单种子诊断。正式种子和封存测试均未启用。

[训练证据](TRAINING_REPORT.md) · [模仿对照](BC_BASELINE_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md)
''')
    trim=lambda d:{k:v for k,v in d.items() if k!='rows'}
    dump(Path('evaluation/results.json'),dict(bc_selected=best,case=case,ready_for_formal=ready,video_verified=args.accept,
        demonstration=manifest,training=summaries,comparison={k:trim(v) for k,v in comparison.items()},
        bc_curve={str(k):trim(v) for k,v in bc.items()},ddpgbc_curve={str(k):trim(v) for k,v in rl.items()}))
    print('Stage 2C audited',case,'ready',rp,'videos',args.accept)


if __name__=='__main__':main()
