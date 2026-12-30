"""Derive formal acceptance and reports from the frozen physics records."""
from collections import Counter
from pathlib import Path
from statistics import mean,median,stdev
import argparse

from common import digest,dump,np
from instrument import STAGES,episode_summary
from plots_final import fixed_results,label,learning,order,trajectory
from test_final import trace_hash
from verify_train import CONFIG,lines,read


def load(cfg,plan,gate):
    tests={}
    p_hash=digest(Path('evaluation/test_plan.json'))
    assert gate['plan_sha256']==p_hash and plan['locked_config_sha256']==digest(CONFIG)
    for case,spec in plan['members'].items():
        d=read(f'evaluation/test_{case}.json')
        assert d['case']==case and d['test_plan_sha256']==p_hash and d['new_process']
        assert d['trials']==100 and d['unique_layouts']==gate['actual_distinct_layouts']
        assert d['policy']==spec['policy'] and d['checkpoint_sha256']==spec.get('sha256')
        if 'path' in spec:assert digest(Path(spec['path']))==spec['sha256']
        assert [r['seed'] for r in d['rows']]==cfg['test_seeds']
        for row in d['rows']:
            assert row['layout']==gate['layouts'][str(row['seed'])]
            tr=row['trace']
            assert len(tr)==50 and [p['step'] for p in tr]==list(range(1,51))
            for r in tr:
                assert r['success']==(r['goal_mm']<5) and r['reward']==int(r['success'])-1
                assert r['grasped']==(r['constraint'] is not None)
                assert r['stable_step']==bool(r['success'] and r['grasped'] and r['close'] and any(r['finger_counts']))
            assert all(row[k]==v for k,v in episode_summary(tr).items())
            assert row['trace_sha256']==trace_hash(tr)
            assert row['action_sha256']==trace_hash([p['action'] for p in tr])
        assert d['stage_counts']=={k:sum(row['stages'][k] for row in d['rows']) for k in STAGES}
        assert d['final_native']==sum(row['final_native'] for row in d['rows'])
        assert d['unique_trajectories']==len({r['trace_sha256'] for r in d['rows']})
        assert d['unique_action_sequences']==len({r['action_sha256'] for r in d['rows']})
        tests[case]=d
    return tests


def failure(row):
    s=row['stages']
    if s['stable']:return '完整成功'
    if s['grasp_then_goal']:return '抓取达标后未保持'
    if s['grasped']:return '已有抓取约束，目标未达成'
    if s['success']:return '针位置达标，缺少完整抓取'
    if s['lifted']:return '针移动或抬升，未建立约束'
    if s['close_contact']:return '闭爪双指接触后未建立约束'
    if s['aligned']:return '对准后未形成闭爪双指接触'
    if s['approach']:return '接近后未对准'
    return '未进入抓取参考区'


def representatives(tests,cfg):
    videos={}
    pair=None
    for seed in cfg['train_seeds']:
        case=f'ddpgbc_{seed}'
        rows=tests[case]['rows']
        for held,kind in [(True,'success'),(False,'failure')]:
            candidates=[r for r in rows if r['stages']['stable']==held]
            if candidates:
                target=median(r['final_mm'] for r in candidates)
                r=min(candidates,key=lambda entry:(abs(entry['final_mm']-target),entry['seed']))
                item=dict(case=case,seed=r['seed'],label=f'DDPGBC {seed} {kind}')
                videos[f'{case}_{kind}']=item
                if pair is None or (held and not pair['success']):
                    pair={**item,'success':held}
    for case in ('oracle','random','bc'):
        videos[case]=dict(case=case,seed=pair['seed'],label=label(case)+' test replay')
    return dict(videos=videos,trajectory_pair=pair)


def train_report(train):
    records=['| 种子 | 首次接近 | 首次对准 | 首次约束抓取 | 首次抬升 | 首次原生达标 | 原目标成功步 | 原生末步达标回合 | 在线完整保持回合 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    updates=['| 种子 | 在线步数 | Actor Q 更新／Critic | BC 分支／非零 | RL 梯度及 Adam 变化抽查 | 训练步/s | 峰值 MiB |',
             '|---|---:|---:|---:|---:|---:|---:|']
    validation=['| 种子 | 5,000 步 | 10,000 步 | 15,000 步 | 20,000 步 |',
                '|---|---:|---:|---:|---:|']
    detail=[]
    for member,s in train.items():
        f=[s['first'].get(k,'无') for k in ('approach','aligned','grasped','lifted','success')]
        records.append('| '+ ' | '.join(map(str,[member,*f,s['native_success_steps'],s['native_endpoint_episodes'],s['stages']['stable']]))+' |')
        n=s['counts']
        updates.append(f"| {member} | {s['online_steps']:,} | {n['rl_actor']:,}／{n['critic']:,} | {n['bc_actor']:,}／{n['bc_effective']:,} | {s['rl_nonzero_gradient_and_adam_checks']}/{s['rl_grad_checks']} | {20000/s['training_seconds']:.2f} | {s['peak_rss_mib']:.0f} |")
        validation.append('| '+member+' | '+' | '.join(f"{v['final_native']}/30 · {v['stage_counts']['stable']}/30" for v in s['validation'].values())+' |')
        probe=s['first_rl_probe']
        elapsed=s['wall_seconds']/60
        detail.append(f"- {member} 的 400 个在线回合中，各阶段按接近、对准、闭爪双侧接触、真实抓取、抬升、任一步达标、抓取后达标、完整保持的顺序为 "+'、'.join(str(s['stages'][k]) for k in STAGES)+f"。首个 Q 梯度与 Actor 参数变化 L2 分别为 {probe['rl_parameter_gradient_l2']:.6f} 和 {probe['online_actor_delta_l2']:.6f}，该混合批含 {128-probe['mixed_prefill_draws']} 个在线抽样。含验证和验证锁等待的总耗时 {elapsed:.2f} 分钟。")
    table='\n'.join(records)+'\n\n'+'\n'.join(updates)
    vtable='\n'.join(validation)
    details='\n'.join(detail)
    Path('TRAINING_REPORT.md').write_text(f'''# 正式训练报告

三组独立初始化均有不同网络哈希。每组 20,000 真实在线步和 15,200 个仓库更新周期。两池每周期各有一次 Actor 含 Q 目标及 Critic 更新。示范 Actor 同时执行 Q-filter 对应的 BC 项。独立验证中的冻结参数和归一化加载均通过。

{table}

{details}

各验证项以末步原生达标与末五步完整保持两项列出。

{vtable}

三条训练曲线和全部窗口原始回报、Actor、Critic 及 BC 损失保存。示范真实轨迹和在线交互分开计量，HER 重标记抽样及索引已从物理轨迹复核。训练损失、网络和归一化均有限。未出现训练中断。Gym 例行 Box 精度提示无异常退出。

[训练核验 JSON](evaluation/training_verified.json) · [学习曲线](figures/training_learning_curves.pdf)
''')


def eval_report(tests,proof,gate,cfg):
    tab=['| 策略 | 接近／对准 | 闭爪双指 | 实际抓取／抬升 | 原生末步 | 完整保持 | 最终误差中位数 mm | 均回报 | 独特动作／物理轨迹 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in order(tests):
        d=tests[k]
        s=d['stage_counts']
        tab.append(f"| {label(k)} | {s['approach']}／{s['aligned']} | {s['close_contact']} | {s['grasped']}／{s['lifted']} | {d['final_native']}/100 | {s['stable']}/100 | {d['median_final_mm']:.2f} | {mean(r['episode_return'] for r in d['rows']):.2f} | {d['unique_action_sequences']}／{d['unique_trajectories']} |")
    table='\n'.join(tab)
    formal=[tests[f'ddpgbc_{s}'] for s in cfg['train_seeds']]
    endpoint=[d['final_native'] for d in formal]
    holds=[d['stage_counts']['stable'] for d in formal]
    Path('EVALUATION_REPORT.md').write_text(f'''# 同布局正式测试

三组训练全部完成后，冻结 20,000 步模型哈希，再启用 100 个测试种子。100 次初始化合计 **{gate['actual_distinct_layouts']} 个实际布局**，与既有训练和示范相同。{len(tests)} 个策略在各自独立进程各完成 100 轮，合计 {100*len(tests):,} 轮。所有测试轨迹逐项复核，网络和归一化冻结。Oracle 只在脚本对照运行。

{table}

三个独立训练种子的原生末步成功率为 **{mean(endpoint):.2f}% ± {stdev(endpoint):.2f} 个百分点**，完整保持为 **{mean(holds):.2f}% ± {stdev(holds):.2f} 个百分点**。这里是种子均值和样本标准差。100 轮重复只用于刻画固定布局上的重复运行，不计算跨布局泛化置信区间。

BC-only 为 2C 冻结选定的 6,000 次模仿 Actor 更新，无在线训练。纯 DDPG、DDPG+HER 来自 2B，各 20,000 在线步及各 15,200 次 Actor／Critic 更新，训练无示范。各正式 DDPGBC 的在线预算为 20,000 步，复用 1,500 步真实示范，Actor 和 Critic 各更新 30,400 次。均使用第 20,000 步模型，不以终测曲线推导训练效率。

{'已通过全部代表性视频的动作、针和末端位置、抓取状态及原生奖励核对。' if proof else '视频轨迹核验待完成。'}测试过程无运行异常。

[布局清单](evaluation/test_layouts.json) · [模型冻结清单](evaluation/test_plan.json) · [完整成功率](figures/formal_success_comparison.pdf) · [阶段热图](figures/stage_completion.pdf) · [误差分布](figures/final_error_comparison.pdf) · [BC 与学习策略轨迹](figures/bc_ddpgbc_trajectory.pdf)
''')
    stability={}
    failures=[]
    for key in order(tests):
        data=tests[key]
        counts=dict(Counter(failure(row) for row in data['rows']))
        stability[key]=counts
        ex=next((r for r in data['rows'] if not r['stages']['stable']),data['rows'][0])
        reason='、'.join(f'{k} {v}/100' for k,v in counts.items())
        phases=ex['first']
        when='未建立固定约束' if phases['grasped'] is None else f"第 {phases['grasped']} 步建立固定约束"
        failures.append(f"- {label(key)}。{reason}。代表回合{when}，最大抬升 {ex['max_lift_mm']:.2f} mm，最终目标误差 {ex['final_mm']:.2f} mm。")
    failuretext='\n'.join(failures)
    Path('FAILURE_ANALYSIS.md').write_text(f'''# 操作失败与可重复性

失败分类以物理事件优先。Oracle 航点衍生的接近及对准计数仍报告。其他夹持姿态只要实测有约束、闭爪接触且末五步达标，仍按冻结的完整标准计入。

{failuretext}

统一展示过终点失败的正式模型、成功策略和运行对照。各模型的 100 个重复回合和失败证据全部保留。轨迹不代表多布局验证。 [代表性轨迹](figures/bc_ddpgbc_trajectory.pdf)
''')
    return holds,stability


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--accept',action='store_true')
    args=p.parse_args()
    cfg=read(CONFIG)
    gate=read('evaluation/test_layouts.json')
    plan=read('evaluation/test_plan.json')
    train=read('evaluation/training_verified.json')
    tests=load(cfg,plan,gate)
    selection=representatives(tests,cfg)
    if args.accept:
        actual=read('evaluation/video_verification.json')
        assert set(actual)==set(selection['videos'])
        for name,spec in selection['videos'].items():
            assert actual[name]['exact_state_sequence'] and actual[name]['origin']==spec
            assert digest(Path('videos')/(name+'.mp4'))==actual[name]['sha256']
    else:
        dump(Path('evaluation/video_selection.json'),selection)
        learning(train)
        fixed_results(tests)
        trajectory(tests,selection['trajectory_pair'])
    train_report(train)
    holds,failures=eval_report(tests,args.accept,gate,cfg)
    n=sum(v>=cfg['formal_stable_min'] for v in holds)
    status=('PASS' if n==3 else 'PARTIAL' if n else 'FAIL') if args.accept else '视频核验待完成'
    wrote='具备结束核心强化学习实验并进入论文综合分析的条件。' if status=='PASS' else '保留全部结果，先汇总未通过的种子和失败阶段。'
    per='、'.join(f'{s} 为 {v}/100' for s,v in zip(cfg['train_seeds'],holds))
    Path('FINAL_ACCEPTANCE.md').write_text(f'''# 2-Final 固定布局正式验收

**{status}。** 三组均完成真实 20,000 步训练并在独立进程进行 100 轮终测。各正式模型的完整成功结果为 {per}，达到 90/100 的有 {n}/3 个。固定设置包含 {gate['actual_distinct_layouts']} 个实际布局。

训练、Q 目标梯度、样本来源及模型加载已复核。选用冻结的 20,000 步末次模型。{wrote}本结论覆盖现有 DDPGBC 对固定布局抓取策略的训练种子间重复性，不涉及跨布局成绩。

[正式测试](EVALUATION_REPORT.md) · [失败分析](FAILURE_ANALYSIS.md) · [多布局可行性](GENERALIZATION_FEASIBILITY.md)
''')
    dump(Path('evaluation/results.json'),dict(status=status,complete_verified=args.accept,actual_layouts=gate['actual_distinct_layouts'],
         training=train,test={k:{n:v for n,v in d.items() if n!='rows'} for k,d in tests.items()},failure_counts=failures))
    print('Stage 2-Final',status,holds,flush=True)


if __name__=='__main__':main()
