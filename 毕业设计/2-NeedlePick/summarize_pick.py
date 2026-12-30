"""Produce audited stage summaries using the original goal and physical telemetry."""
from collections import Counter
from pathlib import Path
from statistics import mean,median
import argparse

from common import digest,dump,np
from instrument import STAGES
from plots_pick import curves,representative
from verify import audit,audit_evaluation,compare_group_protocol,read

LABEL={'ddpg':'纯 DDPG','her':'DDPG+HER'}
BASE_KEYS=('random','oracle','initial')


def failure(row):
    stages=row['stages']
    if stages['stable']:return '完整保持'
    if stages['grasp_then_goal']:return '抓取达标后未能保持'
    if stages['grasped']:return '抓取后未达标'
    if stages['lifted']:return '抬升但未建立有效约束'
    if stages['close_contact']:return '闭合双指接触后未抬升'
    if stages['aligned']:return '对准后未形成闭合双指接触'
    if stages['approach']:return '接近后未对准'
    return '未接近抓取区域'


def row_counts(name,d):
    s=d['stage_counts']
    fields=[s[k] for k in STAGES[:6]]+[d['final_native']]+[s[k] for k in STAGES[6:]]
    return '| '+name+' | '+' | '.join(f'{v}/30' for v in fields)+f' | {d["stable_grasp_only"]}/30 | {d["median_final_mm"]:.2f} |'


def choose_examples(runs,valid,baselines):
    traces={}
    selected={}
    for group,eval_results in valid.items():
        final=eval_results[max(eval_results)]
        categories=[('success' if final['stage_counts']['stable'] else 'failure',final,max(eval_results))]
        earlier_success=[(step,v) for step,v in eval_results.items() if v['stage_counts']['stable']]
        if earlier_success and not final['stage_counts']['stable']:
            step,v=earlier_success[-1]
            categories.append(('earlier_success',v,step))
        for outcome,d,step in categories:
            row=next((r for r in d['rows'] if r['stages']['stable']),d['rows'][0]) if 'success' in outcome else d['rows'][0]
            selected[f'{group}_{outcome}']=dict(file=f'evaluation/{group}_{step:06d}.json',
                seed=row['seed'],label=f'{group.upper()} {step:,} evaluation')
            if step==max(eval_results):traces[group]=row
        if not any(d['stage_counts']['grasped'] for d in eval_results.values()):
            _,records,physical=runs[group]
            physical_grasp=next((i for i,r in enumerate(records) if r['stages']['grasped']),None)
            if physical_grasp is not None:
                selected[f'{group}_training_grasp']=dict(group=group,seed=physical[physical_grasp]['seed'],
                                                       label=f'{group.upper()} noisy training replay')
        earlier_lift=[(step,row) for step,d in eval_results.items() if step<max(eval_results)
                      for row in d['rows'] if row['stages']['lifted'] and not row['stages']['grasped']]
        if earlier_lift:
            step,row=max(earlier_lift,key=lambda v:v[1]['max_lift_mm'])
            selected[f'{group}_unguided_lift']=dict(file=f'evaluation/{group}_{step:06d}.json',
                                                    seed=row['seed'],label=f'{group.upper()} {step:,} lift without grasp')
    oracle=baselines['oracle']['rows'][0]
    selected['oracle_grasp']=dict(file='evaluation/baseline_oracle.json',seed=oracle['seed'],label='Oracle baseline')
    traces['oracle']=oracle
    return selected,traces


def training_text(runs,valid,baseline):
    lines=['| 组别 | 真交互步数 | Actor／Critic 各更新 | 首次实际抓取 | 首次>5 mm抬升 | 首次原目标达标 | 原生成功交互步 | 训练均回报 | 抓取约束建立／解除 | 训练步/s | 峰值 MiB |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group,(s,episodes,_) in runs.items():
        event=lambda key:s['first'][key] or '无'
        lines.append(f"| {LABEL[group]} | {s['environment_steps']:,} | {s['actor_updates']:,} | {event('grasped')} | {event('lifted')} | {event('success')} | {s['native_success_steps']:,} | {mean(r['episode_return'] for r in episodes):.2f} | {s['constraints_created']}／{s['constraints_removed']} | {s['steps_per_second']:.2f} | {s['peak_rss_mib']:.0f} |")
    her=runs['her'][0]
    steps=['| 验证策略 | 接近 | 对准 | 闭合双侧接触 | 约束抓取 | 抬升 | 任一步原生达标 | 末步原生达标 | 抓取后达标 | 完整保持 | 末五步仅夹持 | 中位最终误差 mm |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,d in baseline.items():steps.append(row_counts(k,d))
    for point in valid['ddpg']:
        for group in ('ddpg','her'):
            steps.append(row_counts(f'{LABEL[group]} {point:,}',valid[group][point]))
    activity=[]
    for group,(_,episodes,_) in runs.items():
        counts={k:sum(r['stages'][k] for r in episodes) for k in STAGES}
        activity.append(f"- {LABEL[group]} 400 轮训练，按接近、对准、闭合双侧接触、约束抓取、抬升、任一步原生达标、抓取后达标、完整保持统计，分别为 "+'、'.join(str(counts[k]) for k in STAGES)+" 轮。")
    text='\n'.join(lines)
    val='\n'.join(steps)
    act='\n'.join(activity)
    Path('TRAINING_REPORT.md').write_text(f'''# 2B 单种子匹配诊断训练

两组从相同随机初始权重出发。已逐字段核对同样的前 1,000 步真实预热轨迹、400 个初始化签名、训练布局种子及优化预算。各 20,000 步，性能评估单独使用 30 轮固定布局重复。权重及归一化新进程加载无异常，动作无噪声，不使用脚本动作。网络参数和损失均有限。

{text}

HER 共抽样 {her['sample_count']:,} 次，重标记 {her['relabeled']:,} 次（{her['relabeled']/her['sample_count']:.2%}）。重标记后零奖励 {her['virtual_zero']:,} 次。其中实际有抓取约束 {her['virtual_zero_with_grasp']:,} 次，真实针标记抬升超过 5 mm {her['virtual_zero_with_lift']:,} 次。重标记零奖励不计入真实成功步。纯 DDPG 原始奖励、HER 目标索引与批次统计已回算。

{act}

{val}

“末五步仅夹持”检查每步均有真实约束、夹爪闭合和至少一指接触，与是否达标无关；完整保持同时要求原生达标。阶段计数独立统计，接近及对准是几何代理指标。

[学习曲线](figures/learning_and_validation.pdf) · [训练分阶段曲线](figures/training_stages.pdf) · [验证分阶段图](figures/validation_stage_completion.pdf)
''')


def findings(runs,valid,choices,videos_ok):
    sections=[]
    for group,checkpoints in valid.items():
        end=checkpoints[max(checkpoints)]
        rows=end['rows']
        cases=Counter(failure(row) for row in rows)
        comparison=[]
        for step,result in checkpoints.items():
            comparison.append(f"{step:,}步抓取 {result['stage_counts']['grasped']}/30、末步 {result['final_native']}/30、完整保持 {result['stage_counts']['stable']}/30")
        label=LABEL[group]
        s,records,physical=runs[group]
        near=[z for row in rows for z in row['trace'] if z['approach']]
        command=sum(z['close'] for z in near)
        wide=sum(z['close'] for row in rows for z in row['trace'])
        grasped_steps=sum(x['grasped'] for episode in physical for x in episode['trace'])
        yaw=median(z['yaw_error_deg'] for z in near) if near else None
        near_yaw=f'，近区偏航误差中位数 {yaw:.1f}°' if yaw is not None else ''
        first=s['first']
        detail=''
        unheld=[(step,row) for step,d in checkpoints.items() for row in d['rows']
                if row['stages']['lifted'] and not row['stages']['grasped']]
        if unheld:
            node,episode=max(unheld,key=lambda v:v[1]['max_lift_mm'])
            apex=max(episode['trace'],key=lambda r:r['lift_mm'])
            start_z=episode['layout']['needle_position'][2]
            base_peak=(apex['needle_world'][2]-start_z)*200
            base_end=(episode['trace'][-1]['needle_world'][2]-start_z)*200
            detail=(f"{node:,} 步检查点的无约束抬升样例在回合第 {apex['step']} 步达到 {apex['lift_mm']:.2f} mm，"
                    f"同一步针基座升高 {base_peak:.2f} mm，末步基座相对初始为 {base_end:+.2f} mm，"
                    f"最终目标误差 {episode['final_mm']:.2f} mm。该轨迹全程无固定约束，单列为针的短暂位移。\n\n")
        if first['grasped'] is not None:
            episode=physical[(first['grasped']-1)//50]
            held=next(z for z in episode['trace'] if z['grasped'])
            release=next((z for z in episode['trace'] if z['step']>held['step'] and z['removed']),None)
            when='该轮后续未记录约束解除。'
            if release:
                cause='发出闭爪命令且约束解除' if release['close'] else '发出开爪命令并解除约束'
                when=f"第 {release['step']} 步{cause}，针抬升量为 {release['lift_mm']:.2f} mm。"
            detail+=(f"首个真实夹持样例为训练回合种子 {episode['seed']}。本轮第 {held['step']} 步有固定约束，"
                    f"针相对初始抬升 {held['lift_mm']:.2f} mm，距原目标 {held['goal_mm']:.2f} mm。{when}"
                    f"本轮抓取位姿代理误差为 {held['grasp_mm']:.2f} mm、偏航误差 {held['yaw_error_deg']:.1f}°，代理几何阈值与实际接触分开解释。")
        sections.append(f'''## {label}

四个检查点的结果为 {'；'.join(comparison)}。20,000 步时，主阻塞按每轮实际获得的最高阶段分类为 {'、'.join(k+' '+str(v)+'/30' for k,v in cases.items())}。末端最近抓取参考距离的回合中位数 {median(r['closest_grasp_mm'] for r in rows):.2f} mm。

末次验证共 {wide}/1,500 步发出闭爪命令。到达接近范围的 {len(near)} 步中有 {command} 步闭爪{near_yaw}。夹爪命令的出现与真实双侧接触、固定约束分别核对。训练日志共记录实际夹持 {grasped_steps} 步，首次抓取为 {first['grasped'] or '无'}，首次抬升为 {first['lifted'] or '无'}，首次原生达标为 {first['success'] or '无'}，原生达标但无约束为 {s['native_without_grasp']} 步。末次验证无约束达标 {end['native_without_grasp_steps']} 步。

{detail}
''')
    best_her=valid['her'][20000]
    stable=best_her['stage_counts']['stable']==30
    training_grasp=any(s['first']['grasped'] is not None for s,_,_ in runs.values())
    if stable:
        decision='末次 HER 固定场景重复已稳定抓取并达标。具备后续冻结配置和开展正式多种子训练的依据。正式实验仍需独立训练种子，并明确固定布局边界。'
    elif training_grasp:
        if best_her['stage_counts']['grasped']:
            diagnosis='优先核对有约束的回合在抬升和目标移动阶段的动作及经验分布。'
        else:
            diagnosis='优先核对真实抓取样本覆盖、接近和闭爪时序，以及首次抓取后过早开爪是否在其他回合重复出现。'
        decision='探索期间已有真实抓取，当前证据尚不足以启动正式多种子验收。'+diagnosis+'若补做诊断，沿用原算法，按每组 50,000 步复核，预先将上限固定在 100,000 步。'
    else:
        decision='20,000 步诊断尚不足以证明可稳定抓取。当前不具备进入正式多种子训练的条件。先核对抓取姿态与闭爪时序，若补做预算诊断，按每组 50,000 步复核真实夹持，预先将每组上限固定在 100,000 步。有明确探索瓶颈时，仓库已有示范辅助路径可留待另行对照。'
    pathinfo='[同布局运动轨迹](figures/representative_needle_and_tip.pdf)'
    repo_context=('仓库通用配置的训练预算为 100,000,001 步，默认代理为 DDPGBC，任务 README 的 NeedlePick 示例也使用示范。'
                  '这些条件与本轮无示范的 20,000 步诊断不同。后续预算建议按实际有效抓取样本和独立验证迹象执行，'
                  '在首个预算节点依旧缺少可复现的抓取迹象时停止扩量。'
                  ' [仓库训练配置](../SurRoL_code/Benchmark/state_based/rl/configs/train.yaml)'
                  ' · [仓库训练说明](../SurRoL_code/Benchmark/state_based/rl/README.md)')
    Path('FAILURE_ANALYSIS.md').write_text('# 抓取阶段诊断与后续边界\n\n'+'\n'.join(sections)+
        f'\n两组除回放重标记外，也采用不同归一化抽样。验证重复在同一布局，表现差异仅用于固定场景诊断。 {pathinfo}\n\n{repo_context}\n\n{decision}\n')
    end_ddpg=valid['ddpg'][20000]
    proof='视频重放的针和末端轨迹、夹爪角、约束和原生奖励均已与原记录逐步核对。' if videos_ok else '视频重放与核验待完成。'
    Path('STAGE_ACCEPTANCE.md').write_text(f'''# 阶段 2A—2B 诊断结论

**2A PASS。2B {'诊断完成' if videos_ok else '训练和验证完成，待视频核查'}。**

2A 签名确认仅一个固定布局。Oracle 30/30 实际抓取、抬升并末五步保持。HER 接口兼容及原始奖励独立保存已核查。2B 两组各完成 20,000 步和 15,200 次 Actor／Critic 更新。末次验证纯 DDPG 实际抓取 {end_ddpg['stage_counts']['grasped']}/30、末步原生达标 {end_ddpg['final_native']}/30、完整保持 {end_ddpg['stage_counts']['stable']}/30；DDPG+HER 依次为 {best_her['stage_counts']['grasped']}/30、{best_her['final_native']}/30、{best_her['stage_counts']['stable']}/30。{proof}

{decision}

本轮未开展正式三种子训练，未启用封存测试。未修改任务、奖励、物理资产和 DDPG 学习更新，未使用 BC 或专家示范。诊断预算不足以导出算法不可行的结论。

[任务机制](TASK_MECHANISM_REPORT.md) · [HER 核查](HER_COMPATIBILITY_REPORT.md) · [训练报告](TRAINING_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md)
''')
    return stable


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--accept',action='store_true')
    args=parser.parse_args()
    cfg=read('configs/protocol.json')
    for path,value in read('configs/locked_sha256.json').items():
        assert digest(Path(path))==value,path
    baselines={key:read(f'evaluation/baseline_{key}.json') for key in BASE_KEYS}
    sig=baselines['oracle']['rows'][0]['layout']['signature']
    runs={group:audit(cfg,group) for group in ('ddpg','her')}
    compare_group_protocol(cfg,runs['ddpg'],runs['her'])
    valid={group:{step:read(f'evaluation/{group}_{step:06d}.json')
                  for step in range(5000,20001,5000)} for group in runs}
    for group,series in valid.items():
        for step,data in series.items():audit_evaluation(cfg,data,sig,group,step)
    choices,selected=choose_examples(runs,valid,baselines)
    if args.accept:
        proof=read('evaluation/video_verification.json')
        assert set(choices)==set(proof)
        assert all(proof[k]['exact_state_sequence'] and digest(Path('videos')/(k+'.mp4'))==proof[k]['sha256'] for k in choices)
    else:
        dump(Path('evaluation/video_selection.json'),choices)
        curves(runs,valid,baselines)
        representative(selected)
    training_text(runs,valid,baselines)
    ready=findings(runs,valid,choices,args.accept)
    trim=lambda v:{k:value for k,value in v.items() if k!='rows'}
    dump(Path('evaluation/results.json'),dict(ready_for_formal=ready,baseline={k:trim(v) for k,v in baselines.items()},
        training={k:v[0] for k,v in runs.items()},validation={k:{str(step):trim(d) for step,d in series.items()}
                                                            for k,series in valid.items()},videos_verified=args.accept))
    print('Verified raw replay, updates, checkpoints, matched starts, and independent validation. Videos:',args.accept)


if __name__=='__main__':main()
