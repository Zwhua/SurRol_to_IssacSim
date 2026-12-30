"""Summarize the locked study and apply the original stage acceptance rules."""
import argparse
from pathlib import Path
from math import sqrt
from statistics import mean, median, stdev

from common import digest, dump, np
from evaluate_final import CONFIG, read
from figures_final import learning, test_plots, trajectory
from verify_runs import verify_test, verify_training


def wilson(count,n):
    z=1.959963984540054
    p=count/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,center-half),min(1,center+half)


def paired(success_a,success_b,samples):
    changes=np.asarray(success_a,dtype=np.int8)-np.asarray(success_b,dtype=np.int8)
    return dict(delta_pp=100*float(changes.mean()),
                lower95_pp=100*float(np.percentile(changes[samples].mean(axis=1),2.5)),
                upper95_pp=100*float(np.percentile(changes[samples].mean(axis=1),97.5)))


def metrics(data):
    rows=data['rows']
    first=[r['first_success_step'] for r in rows if r['ever_success']]
    trials=len(rows)
    return dict(final_success=data['final_success'],ever_success=data['ever_success'],
                hold_last5=data['hold_last5'],wilson95=wilson(data['final_success'],trials),
                median_min_mm=data['median_min_mm'],median_final_mm=data['median_final_mm'],
                mean_return=mean(r['episode_return'] for r in rows),
                median_first_step=median(first) if first else None,
                final_mm_p05_p95=np.percentile([r['final_error_mm'] for r in rows],[5,95]).tolist(),
                runtime_exceptions=0)


def choose_evidence(tests, members):
    by_group={}
    for member in members:
        group=f'trained_{member}'
        rows=tests[group]['rows']
        success=[r for r in rows if r['final_success']]
        fail=[r for r in rows if not r['final_success']]
        for label,candidates in (('success',success),('failure',fail)):
            if candidates:
                typical=median(r['final_error_mm'] for r in candidates)
                row=min(candidates,key=lambda r:(label=='success' and not r['hold_last5'],abs(r['final_error_mm']-typical),r['seed']))
                by_group[f'{label}_{member}']={'group':group,'seed':row['seed']}
    member=members[0]
    matched=by_group.get(f'success_{member}') or by_group[f'failure_{member}']
    layout=matched['seed']
    for kind in ('random','oracle',f'untrained_{member}'):
        by_group[kind]={'group':kind,'seed':layout}
    return dict(matched_member=member,matched_layout=layout,videos=by_group)


def make_report(cfg, exp, tests, vals, selection, gate, comparisons, accepted, choices):
    members=cfg['train_seeds']
    summary_header=['| 训练种子 | 首次原生成功步 | 成功转移／20,000 | 达标／末步达标回合 | 平均原始训练回报 | 含验证总耗时 s | 训练步/s | 训练进程峰值 MiB |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|']
    update_header=['| 种子 | 原始交互步数 | Actor／Critic 各自更新 | 优化器抽样 | 重标记次数与比例 | 重标记后奖励为 0 |',
                   '|---|---:|---:|---:|---:|---:|']
    validation_rows=['| 种子 | 5,000 步 | 10,000 步 | 15,000 步 | 20,000 步 | 选定检查点 | SHA-256 |',
                     '|---|---:|---:|---:|---:|---:|---|']
    for seed,(s, episodes) in exp.items():
        summary_header.append(f"| {seed} | {s['first_success_reward_step'] or '无'} | {s['success_transitions']:,} | {s['episodes_any']}／{s['episodes_final']} | {mean(r['episode_return'] for r in episodes):.2f} | {s['wall_seconds']:.1f} | {s['training_steps_per_second']:.2f} | {s['peak_rss_mib']:.0f} |")
        update_header.append(f"| {seed} | {s['environment_steps']:,} | {s['actor_updates']:,} | {s['optimization_draws']:,} | {s['relabeled_draws']:,} ({s['relabeled_draws']/s['optimization_draws']:.2%}) | {s['relabeled_zero']:,} |")
        sel=selection['models'][seed]
        fields=' | '.join(str(v['final_success'])+'/30' for v in sel['validation'].values())
        validation_rows.append(f"| {seed} | {fields} | {sel['selected']['step']:,} | {sel['selected']['sha256']} |")
    training='\n'.join(summary_header)+'\n\n'+'\n'.join(update_header)
    validation='\n'.join(validation_rows)
    nval=len(members)*4*30
    Path('TRAINING_REPORT.md').write_text(f'''# 正式训练报告

种子 71254、71255、71256 均从独立初始化开始，使用同一锁定的仓库 DDPG+HER 配置。各运行 20,000 环境步，总计 60,000 步。独立验证共 {nval} 轮，不计入训练。原始在线样本与 HER 优化器抽样分开记录。Actor／Critic 损失、Q 值和抽样结构保存于逐更新日志。更新期间每组实际 Adam 步数、网络变化及有限值均通过断言。

{training}

末步成功作为验证首要排序值，完整优先级见冻结协议。选模仅依赖以下验证记录。

{validation}

归一化统计、初始网络哈希及选定模型的完整 SHA-256 见 [选模清单](evaluation/selection.json)。全部日志、真实回放和优化器及归一化抽样索引均留存。历史诊断与正式训练使用相同的 HER 和归一化机制，正式种子和匹配门槛不同。

[三种子学习曲线](figures/learning_by_seed.pdf) · [平均曲线与种子波动](figures/learning_mean_variability.pdf) · [历史诊断对照](figures/historical_diagnostics.pdf)
''')
    captions={'random':'Random','oracle':'Oracle'}
    for member in members:
        captions[f'untrained_{member}']=f'初始 Actor {member}'
        captions[f'trained_{member}']=f'DDPG+HER {member}'
    order=['random','oracle']+[f'untrained_{s}' for s in members]+[f'trained_{s}' for s in members]
    table=['| 策略 | 末步／100 | Wilson 95%区间 | 任一步／100 | 末五步／100 | 首次达标步中位数 | 最近／最终误差中位数 mm | 平均回报 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key in order:
        v=vals[key]
        lo,hi=v['wilson95']
        first=v['median_first_step']
        table.append(f"| {captions[key]} | {v['final_success']} | {lo:.2%}–{hi:.2%} | {v['ever_success']} | {v['hold_last5']} | {first if first is not None else '—'} | {v['median_min_mm']:.2f} ／ {v['median_final_mm']:.2f} | {v['mean_return']:.2f} |")
    difference=['| 训练种子 | 对照 | 末步成功率差（百分点） | 配对 bootstrap 95%区间 |',
                '|---|---|---:|---:|']
    for member, pairs in comparisons.items():
        for label,d in pairs.items():
            difference.append(f"| {member} | {label} | {d['delta_pp']:.2f} | {d['lower95_pp']:.2f}–{d['upper95_pp']:.2f} |")
    endpoint=[vals[f'trained_{s}']['final_success'] for s in members]
    hold=[vals[f'trained_{s}']['hold_last5'] for s in members]
    main_table='\n'.join(table)
    diff_table='\n'.join(difference)
    sample=f'同布局样例种子 {choices["matched_layout"]}，学习模型训练种子 {choices["matched_member"]}。末端轨迹来自逐步实测位置。'
    Path('EVALUATION_REPORT.md').write_text(f'''# 封存测试与公平对照

选模清单冻结后启用 100 个封存布局。完整场景和观测／目标初始签名均唯一，均与正式及既有诊断训练和验证布局无重合。正式训练中有 {gate['formal_training_unique_layouts']:,} 个不同场景。随机、Oracle、三种子对应初始与训练后策略均各在独立进程执行 100 轮，每轮 50 步。模型和归一化在评价期间冻结，无探索、更新或回放写入。本次共 800 轮测试，无运行异常。

{main_table}

正式模型末步成功率 **{mean(endpoint):.2f}% ± {stdev(endpoint):.2f} 个百分点**，末五步持续达标率 **{mean(hold):.2f}% ± {stdev(hold):.2f} 个百分点**，均为三个独立种子的均值与样本标准差。

{diff_table}

{sample}逐回合轨迹、奖励、达标标志和重放记录保存在 evaluation/。比例区间按每个模型的 100 轮计算，模型间对照以同布局成对比较。

[成功率](figures/test_success_comparison.pdf) · [误差分布](figures/test_final_error_distribution.pdf) · [末步与稳定保持](figures/test_success_and_hold.pdf) · [实际末端轨迹](figures/test_end_effector_trajectory.pdf)
''')
    if accepted is None:
        status='待视频重放核对'
        next_line='视频与同布局原始测试记录核对后进行正式判定。'
    elif accepted:
        status='PASS'
        next_line='具备进入 NeedlePickRL-v0 训练的前置条件。本轮只完成 NeedleReachRL-v0 正式验收。'
    else:
        status='FAIL'
        next_line='至少一项正式门槛未满足，保留全部结果。当前未达到进入 NeedlePickRL-v0 训练的前置条件。'
    per_model='，'.join(f"{seed} 为 {vals[f'trained_{seed}']['final_success']}/100" for seed in members)
    Path('FINAL_ACCEPTANCE.md').write_text(f'''# 1B-Final 正式验收

**{status}**

三组真实训练及实际网络更新完成。原始任务回放、优化器日志、参数有限值和独立加载已核对。封存测试三模型各 100 轮，末步结果 {per_model}。门槛为每模型至少 90/100，且相对随机及各自初始 Actor 的配对优势达到冻结标准。末五步保持作为独立稳定性指标。

{next_line}

协议修订仅适用于 DDPG+HER 正式验收。阶段 1B 的纯 DDPG 原诊断保持 PARTIAL。

[冻结协议](EXPERIMENT_PROTOCOL.md) · [正式训练报告](TRAINING_REPORT.md) · [封存测试报告](EVALUATION_REPORT.md)
''')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--accept',action='store_true')
    args=parser.parse_args()
    cfg=read(CONFIG)
    for name,expected in read('configs/locked_sha256.json').items():
        assert digest(Path(name))==expected,name
    members=cfg['train_seeds']
    selection=read('evaluation/selection.json')
    gate=read('evaluation/test_layout_gate.json')
    assert selection['protocol_sha256']==digest(CONFIG)
    assert gate['selection_sha256']==digest(Path('evaluation/selection.json'))
    assert gate['test_unique_layouts']==100 and gate['test_training_validation_overlap']==0
    exp={str(member):verify_training(cfg,member) for member in members}
    tests={}
    for group in ('random','oracle'):
        tests[group]=read(f'evaluation/test_{group}.json')
        verify_test(tests[group],cfg,gate)
    for member in members:
        model=selection['models'][str(member)]
        for policy,key in (('trained','selected'),('untrained','initial')):
            status=f'{policy}_{member}'
            data=read(f'evaluation/test_{status}.json')
            assert data['training_seed']==member and data['policy']==policy
            verify_test(data,cfg,gate,model[key])
            tests[status]=data
    vals={k:metrics(d) for k,d in tests.items()}
    rng=np.random.RandomState(cfg['acceptance']['bootstrap_seed'])
    samples=rng.randint(0,100,size=(cfg['acceptance']['bootstrap_resamples'],100))
    final={key:[r['final_success'] for r in d['rows']] for key,d in tests.items()}
    comparisons={str(member):{f'Random':paired(final[f'trained_{member}'],final['random'],samples),
                      '初始 Actor':paired(final[f'trained_{member}'],final[f'untrained_{member}'],samples)}
                 for member in members}
    choices=choose_evidence(tests,members)
    fields={str(member):{'test_count_ok':vals[f'trained_{member}']['final_success']>=cfg['acceptance']['min_endpoint_success'],
                        'paired_advantage_ok':all(v['delta_pp']>=cfg['acceptance']['min_improvement_pp'] and v['lower95_pp']>0
                           for v in comparisons[str(member)].values())} for member in members}
    judgment=None
    if args.accept:
        proof=read('evaluation/video_verification.json')
        assert proof['selection_sha256']==digest(Path('evaluation/selection.json'))
        assert set(proof['videos'])==set(choices['videos'])
        for name,spec in choices['videos'].items():
            recorded=proof['videos'][name]
            assert recorded['seed']==spec['seed'] and recorded['group']==spec['group']
            path=Path(recorded['path'])
            assert digest(path)==recorded['sha256']
        judgment=all(all(fields[member].values()) for member in fields)
    else:
        diagnostic=read('../1B-HER/evaluation/comparison_summary.json')
        dump(Path('evaluation/video_selection.json'),choices)
        learning(exp,selection,diagnostic)
        test_plots(tests,vals,members)
        trajectory(tests,choices)
    make_report(cfg,exp,tests,vals,selection,gate,comparisons,judgment,choices)
    dump(Path('evaluation/results.json'),dict(training={k:s for k,(s,_) in exp.items()},test=vals,
         comparisons=comparisons,criteria=fields,pass_formal=judgment))
    print('Verified training, HER samples, and all eight test groups; acceptance:',judgment)


if __name__=='__main__':
    main()
