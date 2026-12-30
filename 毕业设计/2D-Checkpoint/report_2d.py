"""Generate 2D reports from source records and verified physics."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import mean, median
import argparse

from common import digest, dump, np, torch
from her_replay import weights_digest
from plots_2d import formal, history
from select_models import validation_key
from test_final import trace_hash
from verify_train import CONFIG, lines, read

_source = spec_from_file_location('final_report_helpers', '../2-Final/report.py')
_previous = module_from_spec(_source)
_source.loader.exec_module(_previous)
failure, load = _previous.failure, _previous.load


def write(path, body):
    Path(path).write_text(body, encoding='utf-8')


def table(*rows):
    return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)


def first_step(episode, key):
    value = episode['first'][key]
    return '无' if value is None else value


def historical():
    results = {}
    weights = {}
    for point in (15000, 20000):
        data = read(f'evaluation/historical_{point}.json')
        assert data['exact_archived_rollouts'] == data['trials'] == 30 and data['unique_layouts'] == 1
        model = Path(f'../2-Final/checkpoints/seed_72413/step_{point:06d}.pt')
        checkpoint = torch.load(str(model), map_location='cpu', weights_only=True)
        assert checkpoint['environment_steps'] == point and digest(model) == data['checkpoint_sha256']
        assert checkpoint['optimizer_updates'] == (point-1000)//50*40
        assert all(torch.isfinite(value).all() for value in checkpoint['model'].values())
        norm = {key:{k:v.tolist() for k,v in values.items()} for key,values in checkpoint['normalizers'].items()}
        assert all(np.isfinite(n['mean']).all() and (np.asarray(n['std'])>0).all() for n in norm.values())
        actor = {k:v for k,v in checkpoint['model'].items() if k.startswith('actor.')}
        weights[str(point)] = dict(checkpoint_sha256=digest(model), actor_weights_sha256=weights_digest(actor),
                                  normalizers=norm, probe_action=checkpoint['probe_action'].tolist())
        results[point] = data
    assert len({d['process_id'] for d in results.values()}) == 2
    before, after = (data['rows'][0] for data in results.values())
    assert before['layout'] == after['layout']
    assert weights['15000']['actor_weights_sha256'] != weights['20000']['actor_weights_sha256']
    dump(Path('evaluation/historical_weights_and_norms.json'), weights)
    deltas = []
    for key in ('observation','goal'):
        a, b = [weights[str(point)]['normalizers'][key] for point in results]
        deltas.append(f"- {key} 归一化的均值与标准差变化的 L2 范数分别为 {np.linalg.norm(np.asarray(a['mean'])-b['mean']):.6f} 和 {np.linalg.norm(np.asarray(a['std'])-b['std']):.6f}。")
    deltas = '\n'.join(deltas)
    samples = []
    phases = []
    for point, data in results.items():
        episode = data['rows'][0]
        row = min(episode['trace'], key=lambda frame:frame['grasp_mm'])
        actions = '、'.join(f'{v:+.3f}' for v in episode['trace'][0]['action'])
        samples.append(f"- {point:,} 步的模型在同一初始观测上的首步动作（XYZ、偏航、夹爪）为 {actions}。最接近参考点发生在回合第 {row['step']} 步，距离 {row['grasp_mm']:.2f} mm，偏航误差 {row['yaw_error_deg']:.2f}°，夹爪命令 {row['action'][4]:+.3f}，双指接触数 {row['finger_counts'][0]}／{row['finger_counts'][1]}。")
        phases.append([f'{point:,}',*[first_step(episode,k) for k in ('approach','aligned','close_contact','grasped','lifted','success')],
                       f"{data['stage_counts']['stable']}/30",f"{episode['max_lift_mm']:.2f}",f"{data['median_final_mm']:.2f}"])
    phase_table = table(['检查点','接近','对准','闭爪双指','约束抓取','抬升','原生达标','完整保持','最大抬升 mm','最终误差 mm'],
                        ['---']+['---:']*9, *phases)
    audit = lines('../2-Final/logs/seed_72413/updates.jsonl')
    window = []
    for point in results:
        selected = [r for r in audit if point-1000 < r['step'] <= point]
        assert len(selected)==800
        window.append([f'{point:,}', *(f"{mean(r[k] for r in selected):.5f}" for k in
                       ('mixed_critic_q','mixed_critic_loss','mixed_actor_loss','bc_loss')),
                       sum(r['bc_active'] for r in selected)])
    losses = table(['窗口终点','混合池 Q 均值','Critic 损失均值','Actor 损失均值','BC 损失均值','BC 项非零次数'],
                   ['---']+['---:']*5,*window)
    actions = '\n'.join(samples)
    write('HISTORICAL_FAILURE_ANALYSIS.md', f'''# 历史种子 72413 的独立复核

两个独立进程采用历史验证的 30 个种子重新推理，实际只有 1 个布局。每个检查点的 30 条动作及物理轨迹均与各自历史记录一致。加载前核对模型文件哈希，使用文件各自的 Actor 和观测／目标归一化，复算保存的探针动作，推理前后均核对权重和归一化不变。所有数据都是事后诊断，2-Final 的 PARTIAL 结论保持原样。

表中接近至原生达标为同一代表回合的首次触发步。

{phase_table}

{actions}

两个存档各自的 Actor 哈希和归一化统计均有变化。

{deltas}

以下是检查点前 1,000 个在线步对应的 800 次历史仓库更新。仅作描述性对照，现有证据把操作退化定位到抓取前的姿态对准与闭爪接触，无法从这些统计单独确定训练退化的原因。

{losses}

[15,000 步推理](evaluation/historical_15000.json) · [20,000 步推理](evaluation/historical_20000.json) · [Actor 及归一化记录](evaluation/historical_weights_and_norms.json) · [操作轨迹对比](figures/historical_72413_trajectories.pdf)
''')
    history(results)
    return results


def layout_report():
    d = read('evaluation/random_layout_probe.json')
    n = d['episodes']
    no_close = sum(row['closed_steps']==0 for row in d['rows'][:-1])
    s = d['stage_counts']
    write('RANDOM_LAYOUT_FEASIBILITY.md', f'''# 随机布局变体可行性

项目的 Gym 注册入口 NeedlePickRL-v0 使用 `needle_pick_RL_2:NeedlePickRL`，针 XY、偏航与目标均固定。另一个源码入口 `needle_pick_RL:NeedlePickRL` 继承同一 `psm_env_RL_2.PsmEnv`，在 Gym 未注册。本轮仅在探针进程中临时添加一个 50 步别名，直接加载源码。标准 NeedlePick-v0 使用 `needle_pick:NeedlePick`，经 `psm_env_full.py` 导入 dvrk 等组件。当前 Conda 环境实测标准入口报 `{d['standard']['error']}`，可启动的随机化变体无需该依赖。

随机变体把针 XY 分别在工作区中心附近均匀扰动 ±0.05 个仿真长度单位，对应实际任务中的 ±10 mm（SCALING=5）。针初始偏航为均匀采样 −90° 至 +90°。目标 XY 为工作区中心叠加标准差 10 mm 的独立高斯扰动，目标 Z 固定为上界下方 40 mm。随机性来自全局 NumPy，探针同时控制 NumPy 与 Gym 种子。{n} 个种子得到 {d['unique_layouts']} 个实际不同布局，重复首个种子的状态与轨迹完全一致。

Oracle 依据实际针位姿和目标重建四个航点。50 步试跑中，接近 {s['approach']}/{n}、进入几何对准区 {s['aligned']}/{n}、真实抓取 {s['grasped']}/{n}、完整保持 {s['stable']}/{n}。{no_close}/{n} 轮全程没有闭爪命令，探针与现有 Oracle 组合尚不能直接生成多布局成功示范。几何对准参考区与 Oracle 切换航点阈值各自独立。另一个差异是随机变体的 `_meet_contact_constraint_requirement()` 直接返回 True，固定任务使用抬升门槛。两者抓取条件应各自报告。

19 维观测、3 维目标、5 维动作和原有逐步／批量奖励接口已实测。现有 DDPG Actor 能生成合法维度的动作，HER 批量奖励与距离计算一致。DDPGBC 框架具备复用所需的接口基础，固定布局示范的跨布局有效性和训练效果尚无实验证据。此次仅运行少量原有脚本和接口探针。

[随机变体源码](../SurRoL_code/Benchmark/state_based/surrol/tasks/needle_pick_RL.py) · [注册入口](../SurRoL_code/Benchmark/state_based/surrol/gym/__init__.py) · [探针逐步数据](evaluation/random_layout_probe.json)
''')


def train_report(train):
    overview = []
    for seed, run in train.items():
        c = run['counts']
        f = run['first']
        overview.append([seed, f"{run['online_steps']:,}", f"{c['rl_actor']:,}／{c['critic']:,}",
                         f"{c['bc_actor']:,}／{c['bc_effective']:,}",
                         f"{run['rl_nonzero_gradient_and_adam_checks']}/{run['rl_grad_checks']}",
                         f['grasped'], f['lifted'], f['success'], run['native_success_steps'],
                         run['stages']['stable'],f"{20000/run['training_seconds']:.2f}",f"{run['peak_rss_mib']:.0f}"])
    summary = table(['种子','在线步','Actor 含 Q／Critic','BC 分支／非零','梯度及更新抽查','首次抓取','首次抬升',
                      '首次原生达标','原目标成功步','在线完整保持回合','训练步／秒','峰值 MiB'],
                    ['---']+['---:']*11,*overview)
    write('TRAINING_REPORT.md', f'''# 三个新种子的真实训练

各种子独立初始化并复用 2C 的 30 条示范（1,500 个真实示范步，1 个实际布局、1 条不同轨迹）。共 60,000 个在线步、12 次冻结校验运行，每次 30 轮。原有 DDPGBC 的 Actor 和 Critic 每周期分别在混合池、独立示范池更新，未来 HER 的重标记与在线原任务成功独立计量。每一轮有效检查点都保存了网络及对应的归一化。

{summary}

各阶段、回报、Actor／Critic 损失、Q-filter、HER 重标记抽样及真实轨迹在对应种子日志中完整保留。记录、权重和归一化均通过复核。在线训练含探索噪声，在线抓取统计与冻结推理分别计数。

[训练验核](evaluation/training_verified.json) · [学习曲线](figures/training_learning_curves.pdf)
''')


def compare(train, plan):
    rows = []
    for seed, pair in plan['pairs'].items():
        validation = train[seed]['validation']
        order = sorted(map(int, validation),key=lambda point:validation_key(point,validation[str(point)]))
        assert pair['ranking']==order and pair['selected_step']==order[0]
        for point, record in validation.items():
            rows.append([seed,f'{int(point):,}',f"{record['stage_counts']['stable']}/30",f"{record['final_native']}/30",
                         f"{record['median_final_mm']:.4f}",'B' if int(point)==order[0] else ''])
    comparison = table(['种子','检查点','完整保持','末步达标','最终误差中位数 mm','选为 B'],
                       ['---','---:','---:','---:','---:','---'],*rows)
    write('CHECKPOINT_COMPARISON.md',f'''# 验证检查点选择

在启用任何正式测试前，对每个种子的四个检查点优先选完整保持率最高者。依次用末步原生成功率、最终误差中位数、较早检查点破同分。计算使用原始距离精度。A 组固定末次模型，B 组保存选出的模型哈希和归一化统计。

{comparison}

[冻结选模清单](evaluation/test_plan.json) · [各检查点验证图](figures/validation_checkpoint_success.pdf)
''')


def formal_reports(train, plan, gate, tests, accepted):
    pairs = plan['pairs']
    config = read(CONFIG)
    choices = {}
    for point, kind in [(15000,'success'),(20000,'failure')]:
        d = read(f'evaluation/historical_{point}.json')
        choices[f'historical_72413_{point}_{kind}'] = dict(
            case=f'historical_{point}', seed=d['rows'][0]['seed'],
            label=f'Historical 72413 {point} {kind}')
    for key, test in tests.items():
        for stable, kind in [(True, 'success'),(False, 'failure')]:
            pool = [r for r in test['rows'] if r['stages']['stable']==stable]
            if pool:
                middle = median(r['final_mm'] for r in pool)
                chosen = min(pool,key=lambda r:(abs(r['final_mm']-middle),r['seed']))
                choices[f'{key}_{kind}'] = dict(case=key, seed=chosen['seed'], label=f'2D {key} {kind}')
    if accepted:
        proof = read('evaluation/video_verification.json')
        assert choices=={name:item['origin'] for name,item in proof.items()}
        for name, value in proof.items():
            assert value['exact_state_sequence'] and int(value['nb_frames'])==51
            assert digest(Path(f'videos/{name}.mp4'))==value['sha256']
            actual = read(f'evaluation/video_{name}.json')
            source = read(f"evaluation/test_{value['origin']['case']}.json")
            row = next(r for r in source['rows'] if r['seed']==value['origin']['seed'])
            assert actual['test_source_sha256']==row['trace_sha256']==trace_hash(row['trace'])
    else:
        dump(Path('evaluation/video_selection.json'), dict(videos=choices))
        formal(train, pairs, tests)

    rows = []
    counts = {}
    differences = []
    for seed, pair in pairs.items():
        counts[seed] = {}
        for g in ('A','B'):
            d = tests[pair[g]]
            s = d['stage_counts']
            detail = dict(Counter(failure(row) for row in d['rows']))
            counts[seed][g] = dict(checkpoint=plan['members'][pair[g]]['step'], native=d['final_native'],
                                   stable=s['stable'], median_final_mm=d['median_final_mm'],
                                   grasped=s['grasped'], lifted=s['lifted'], source=pair[g], failure_counts=detail)
            rows.append([seed,g,f"{counts[seed][g]['checkpoint']:,}",f"{s['approach']}／{s['aligned']}",
                         f"{s['grasped']}／{s['lifted']}",f"{d['final_native']}/100",f"{s['stable']}/100",
                         f"{d['median_final_mm']:.2f}", d['unique_trajectories'], 'B 复用 A' if g=='B' and pair['A']==pair['B'] else ''])
        summary = counts[seed]
        differences.append(summary['B']['stable']-summary['A']['stable'])
    tab = table(['种子','组','步数','接近／对准','约束抓取／抬升','原生末步','完整保持','最终误差 mm','独特轨迹','复用'],
                ['---','---','---:','---:','---:','---:','---:','---:','---:','---'],*rows)
    phase_rows = []
    for key, tested in tests.items():
        failures = Counter(failure(row) for row in tested['rows'])
        phase_rows.append(f"- {key}（{plan['members'][key]['step']:,} 步） · "+
                          '、'.join(f'{label} {n}/100' for label,n in failures.items())+'。')
    phases = '\n'.join(phase_rows)
    reused = sum(pair['A']==pair['B'] for pair in pairs.values())
    a_pass = sum(d['A']['stable']>=config['formal_stable_min'] for d in counts.values())
    b_pass = sum(d['B']['stable']>=config['formal_stable_min'] for d in counts.values())
    status = ('PASS' if b_pass==3 else 'PARTIAL' if b_pass else 'FAIL') if accepted else '待视频核验'
    if any(d>0 for d in differences):
        conclusion = '验证选模在至少一个新种子中保留了末次模型已丢失的部分或全部完整抓取成绩。'
    elif any(d<0 for d in differences):
        conclusion = '验证选模在至少一个新种子中的终测成绩下降，未观察到完整保持成绩改善。'
    elif b_pass:
        conclusion = '验证选模保留了达到门槛的固定布局策略，与末次模型的完整保持成绩持平。'
    else:
        conclusion = '两组完整保持次数持平，验证选模未产生满足门槛的策略。'
    if any(d<0 for d in differences) and any(d>0 for d in differences):
        conclusion += '另有种子的 B 组低于 A 组，选模改善并不一致。'
    layout_count = gate['actual_distinct_layouts']
    pending = '视频逐帧核对通过。' if accepted else '代表性视频核对进行中。'
    mean_delta = mean(differences)
    write('EVALUATION_REPORT.md',f'''# 末次模型与验证最优检查点的正式对照

在训练结束并冻结后统一启用 100 个测试种子，实际包含 {layout_count} 个场景，与训练和验证布局相同。A/B 理论上有 6 个模型名额，{reused} 处重复引用，共在独立进程实际执行 {len(tests)} 个模型和 {100*len(tests)} 轮。每次重置核查激活标志为初始值、无抓取约束。各模型冻结执行自身 Actor 和归一化。测试动作、物理状态、约束、5 mm 原生阈值及末五步完整保持均按原始轨迹复加核对。{pending}

{tab}

A 组达标 {a_pass}/3，B 组达标 {b_pass}/3。三种子平均的 B−A 完整保持次数变化为 {mean_delta:+.2f} 次／100。{conclusion}

{phases}

100 轮同一布局是固定布局重复运行，轨迹数如表所列；未见布局泛化需要新的布局条件。测试回合和模型选择数据各自归档。

[冻结模型](evaluation/test_plan.json) · [固定布局状态](evaluation/test_layouts.json) · [正式对照图](figures/best_vs_last_formal.pdf)
''')
    write('FINAL_ACCEPTANCE.md',f'''# 阶段 2D 正式验收

**{status}。** 三个新种子分别完成 20,000 步真实交互及 Actor／Critic 优化，均有强化学习 Q 梯度和参数变化证据。选模规则在训练前冻结。各正式模型可独立执行，B 组达到至少 90/100 完整稳定抓取的有 {b_pass}/3，A 组有 {a_pass}/3。{conclusion}{pending}

本阶段结束计划内的固定布局训练，可以进入论文综合分析。2-Final 保留原 PARTIAL 结论。72413 的历史诊断成绩单独入档，当前正式成绩对应 {layout_count} 个布局。

[完整正式成绩](EVALUATION_REPORT.md) · [历史复核](HISTORICAL_FAILURE_ANALYSIS.md) · [原 2-Final 验收](../2-Final/FINAL_ACCEPTANCE.md)
''')
    dump(Path('evaluation/results.json'),dict(status=status,complete_verified=accepted,layout_count=layout_count,
         original_stage_status='PARTIAL',unique_models=len(tests),actual_test_episodes=100*len(tests),
         reused_models=reused,A_passing=a_pass,B_passing=b_pass,pair_counts=counts,verified_video_count=len(choices) if accepted else 0))
    print('2D',status,counts,flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--history-only',action='store_true')
    group.add_argument('--accept',action='store_true')
    args = parser.parse_args()
    if args.history_only or not args.accept:
        historical()
        layout_report()
    if args.history_only:
        return
    config = read(CONFIG)
    plan = read('evaluation/test_plan.json')
    gate = read('evaluation/test_layouts.json')
    train = read('evaluation/training_verified.json')
    tests = load(config,plan,gate)
    train_report(train)
    compare(train,plan)
    formal_reports(train,plan,gate,tests,args.accept)


if __name__=='__main__':
    main()
