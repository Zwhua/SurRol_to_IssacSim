"""Reconcile raw simulation and sampler provenance and build the comparison."""

import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import digest, dump, np


HERE = Path('.')
PURE = Path('../1B')
SEED = 'seed_71251'
CFG = HERE / 'EXPERIMENT_CONFIG.json'
METRICS = ('ever_success', 'final_success', 'hold_last5')


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def percent(numerator, denominator):
    return f'{numerator / denominator:.2%}' if denominator else '—'


def verify_draws(draws, available, raw, threshold):
    assert draws.ndim == 3 and draws.shape[2] == 5
    for first in range(0, len(draws), 128):
        chunk = draws[first:first+128]
        episode, action, future, reward, original_reward = (chunk[:, :, i] for i in range(5))
        assert np.all((episode >= 0) & (episode < available[first:first+len(chunk), None]))
        assert np.all((action >= 0) & (action < 50))
        assert np.all((future == -1) | ((future > action) & (future <= 50)))
        index = episode * 50 + action
        assert np.array_equal(raw['r'][index, 0], original_reward)
        goal = raw['g'][index].copy()
        mask = future >= 0
        goal[mask] = raw['ag_next'][(episode * 50 + future - 1)[mask]]
        reconstructed = (np.linalg.norm(raw['ag_next'][index] - goal, axis=-1) < threshold).astype(int) - 1
        assert np.array_equal(reward, reconstructed)


def load_experiment(cfg):
    p = HERE / 'logs' / SEED
    q = PURE / 'logs' / SEED
    her, pure = [read_json(d / 'summary.json') for d in (p, q)]
    for key in ('seed', 'environment_steps', 'actor_updates', 'critic_updates'):
        assert her[key] == pure[key]
    assert her['protocol_sha256'] == digest(CFG)
    for manifest in ('locked_sha256.json', 'pure_reference_sha256.json'):
        for file, expected in read_json(HERE / manifest).items():
            assert digest(Path(file)) == expected, file

    her_episodes, pure_episodes = [read_jsonl(folder / 'episodes.jsonl') for folder in (p, q)]
    for new, old in zip(her_episodes, pure_episodes):
        assert new['seed'] == old['seed']
        assert new['initial']['signature'] == old['initial']['signature']
    assert len(her_episodes) == len(pure_episodes) == cfg['diagnostic_steps'] // 50
    assert len({row['initial']['signature'] for row in her_episodes}) == len(her_episodes)
    her_updates = read_jsonl(p / 'updates.jsonl')
    assert len(her_updates) == her['actor_updates']
    assert all(np.isfinite(row['actor_loss']) and np.isfinite(row['critic_loss']) for row in her_updates)
    assert [row['update'] for row in her_updates] == list(range(1, len(her_updates) + 1))
    norm_updates = read_json(p / 'normalizer_draws.json')
    assert len(norm_updates) == len(her_episodes)

    task = read_json(p / 'task.json')
    threshold = task['distance_threshold_bullet_units']
    first_steps = cfg['warmup_steps']
    preflight = read_json(HERE / 'logs/preflight/audit.json')
    with np.load(HERE / 'logs/preflight/online_replay.npz', allow_pickle=False) as raw_preflight:
        preflight_draws = np.load(HERE / 'logs/preflight/her_draws.npy', allow_pickle=False)
        verify_draws(preflight_draws, np.full(len(preflight_draws), cfg['preflight_episodes']), raw_preflight, threshold)
    with np.load(p / 'online_replay.npz', allow_pickle=False) as raw, np.load(p / 'her_draws.npz', allow_pickle=False) as audited, np.load(q / 'online_replay.npz', allow_pickle=False) as original:
        for key in raw.files:
            assert np.isfinite(raw[key]).all()
            assert np.array_equal(raw[key][:first_steps], original[key][:first_steps])
        done_indices = np.flatnonzero(raw['dones'])
        assert np.array_equal(done_indices, np.arange(49, her['environment_steps'], 50))
        assert np.array_equal(raw['dones'], raw['time_limit'])
        assert np.array_equal(raw['r'], raw['native_success'] - 1)
        original_distance = np.linalg.norm(raw['ag_next'] - raw['g'], axis=-1)
        assert np.array_equal(original_distance < threshold, raw['native_success'][:, 0].astype(bool))
        hits = np.flatnonzero(raw['native_success'])
        assert len(hits) == her['success_transitions']
        assert (int(hits[0]) + 1 if len(hits) else None) == her['first_success_reward_step']

        updates = audited['optimizer']
        norm = audited['normalization']
        available = np.array([row['step'] // 50 for row in her_updates])
        trajectory = {key: raw[key] for key in ('r', 'g', 'ag_next')}
        verify_draws(updates, available, trajectory, threshold)
        verify_draws(norm, np.arange(1, len(norm) + 1), trajectory, threshold)
        assert np.all(norm[:, :, 0] == np.arange(len(norm))[:, None])
        for draws, rows in ((updates, her_updates), (norm, norm_updates)):
            mask = draws[:, :, 2] >= 0
            assert np.array_equal(mask.sum(axis=1), [row['relabeled'] for row in rows])
            assert np.array_equal((mask & (draws[:, :, 3] == 0)).sum(axis=1),
                                  [row['relabeled_reward_zero'] for row in rows])
            assert np.array_equal((draws[:, :, 4] == 0).sum(axis=1),
                                  [row['original_target_zero'] for row in rows])
        sampling = {key: sum(row[key] for row in her_updates) for key in
                    ('batch_size', 'relabeled', 'relabeled_reward_zero', 'original_target_zero')}
        sampling['normalization_draws'] = int(norm.shape[0] * norm.shape[1])
        sampling['normalization_relabeled'] = int((norm[:, :, 2] >= 0).sum())
        sampling['normalization_relabeled_reward_zero'] = int(((norm[:, :, 2] >= 0) & (norm[:, :, 3] == 0)).sum())
        sampling['first_update'] = her_updates[0]
    return her, pure, her_episodes, pure_episodes, sampling, preflight


def load_validation(cfg):
    initial = read_json(PURE / 'evaluation/baseline_untrained.json')
    all_her = {0: initial}
    all_pure = {0: initial}
    match_layouts = [row['layout']['signature'] for row in initial['rows']]
    assert len(set(match_layouts)) == len(cfg['validation_seeds'])
    for step in range(cfg['checkpoint_interval'], cfg['diagnostic_steps'] + 1, cfg['checkpoint_interval']):
        name = f'{SEED}_step_{step:06d}.json'
        for group, base in ((all_her, HERE), (all_pure, PURE)):
            result = read_json(base / 'evaluation' / name)
            assert [row['layout']['signature'] for row in result['rows']] == match_layouts
            assert [row['seed'] for row in result['rows']] == cfg['validation_seeds']
            assert result['checkpoint_sha256'] == digest(base / 'checkpoints' / SEED / f'step_{step:06d}.pt')
            assert result['evaluation_env_steps'] == len(cfg['validation_seeds']) * 50
            group[step] = result
    return all_her, all_pure


def validation_row(label, result):
    return (f'| {label} | {result["ever_success"]}/{result["trials"]} | {result["final_success"]}/{result["trials"]} | '
            f'{result["hold_last5"]}/{result["trials"]} | {result["median_min_mm"]:.2f} | {result["median_final_mm"]:.2f} | '
            f'{mean(row["episode_return"] for row in result["rows"]):.2f} |')


def curve(cfg, her_eps, pure_eps, her, pure):
    combined = [('DDPG', pure_eps, pure, '#617386'), ('DDPG+HER', her_eps, her, '#007B70')]
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.8), constrained_layout=True)
    for label, episodes, series, color in combined:
        returns = np.array([row['episode_return'] for row in episodes])
        window = 20
        smooth = np.convolve(returns, np.full(window, 1/window), mode='valid')
        steps = [row['step'] for row in episodes]
        ax[0,0].plot(steps[window-1:], smooth, label=label, color=color)
        ax[0,1].plot(steps, [row['buffer_success_count'] for row in episodes], label=label, color=color)
        ax[1,0].plot(list(series), [100*row['final_success']/row['trials'] for row in series.values()], label=label, marker='o', color=color)
        ax[1,1].plot(list(series), [row['median_min_mm'] for row in series.values()], label=label+' closest', marker='o', color=color)
        ax[1,1].plot(list(series), [row['median_final_mm'] for row in series.values()], label=label+' final', marker='s', linestyle='--', color=color)
    ax[0,0].set(title='Original-goal training return', ylabel='20-episode trailing mean')
    ax[0,1].set(title='Original-goal successes in online data', ylabel='Cumulative successful transitions')
    ax[1,0].set(title='Independent validation at final step', ylabel='Success (%)', ylim=(-4,104))
    ax[1,0].axhline(cfg['diagnostic_end_success_goal'] / len(cfg['validation_seeds']) * 100,
                   color='#b88b27', linestyle=':', label='Diagnostic target')
    ax[1,1].set(title='Independent validation distance', ylabel='Median distance (mm)')
    ax[1,1].axhline(5, color='black', linestyle=':', label='Native threshold')
    for axes in ax.flat:
        axes.set_xlabel('Training environment steps')
        axes.legend(fontsize=8)
        axes.grid(alpha=.25)
    fig.savefig('figures/ddpg_her_comparison.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.4), constrained_layout=True)
    labels = ['Any step', 'Final step', 'Last 5 steps']
    styles = ('-', '--', ':')
    for group, series, color in [('DDPG', pure, '#617386'), ('DDPG+HER', her, '#007B70')]:
        for name, key, style in zip(labels, METRICS, styles):
            ax.plot(list(series), [100*row[key]/row['trials'] for row in series.values()],
                    label=f'{group} · {name}', color=color, linestyle=style, marker='o', markersize=4)
    ax.set(xlabel='Training environment steps', ylabel='Success (%)', ylim=(-4,104))
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.savefig('figures/validation_success.png',dpi=180)
    plt.close(fig)


def choose_videos(her):
    def find(kind):
        for step, result in reversed(list(her.items())):
            if not step:
                continue
            records = result['rows']
            if kind == 'success':
                candidates = [row for row in records if row['final_success']]
            elif kind == 'transient':
                candidates = [row for row in records if row['ever_success'] and not row['final_success']]
            else:
                candidates = [row for row in records if not row['final_success']]
            if candidates:
                target = np.median([row['final_error_mm'] for row in candidates])
                row = min(candidates, key=lambda r: (kind == 'success' and not r['hold_last5'],
                                                     abs(r['final_error_mm']-target)))
                return {'step':step,'seed':row['seed'],'success':row['final_success'],'held':row['hold_last5']}
        return None

    targets = {kind:find(kind) for kind in ('success','failure','transient')}
    selected = targets['success'] or targets['failure']
    targets['pure_ddpg_same_layout'] = {'step':selected['step'],'seed':selected['seed']}
    dump(HERE / 'evaluation/video_selection.json', targets)
    return selected


def plot_matched_layout(selection, her, pure):
    step, seed = selection['step'], selection['seed']
    fig, ax = plt.subplots(figsize=(8.4, 4.4), constrained_layout=True)
    for label, color, checkpoints in (('DDPG', '#617386', pure), ('DDPG+HER', '#007B70', her)):
        row = next(row for row in checkpoints[step]['rows'] if row['seed'] == seed)
        ax.plot([sample['step'] for sample in row['trace']],
                [sample['error_mm'] for sample in row['trace']], color=color, label=label)
    ax.axhline(5, color='black', linestyle=':', label='Native threshold')
    ax.set(title=f'Matched validation layout {seed} at {step:,} training steps',
           xlabel='Control step', ylabel='Distance to original goal (mm)')
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig('figures/matched_layout_distance.png', dpi=180)
    plt.close(fig)


def write_reports(cfg, her, pure, htrain, ptrain, samples, preflight, hval, pval):
    table_header = ['| 策略／训练步数 | 任一步 | 末步 | 末五步 | 中位最近距离 mm | 中位最终距离 mm | 平均回报 |',
                    '|---|---:|---:|---:|---:|---:|---:|']
    prev = PURE / 'evaluation'
    baseline = [validation_row(name, read_json(prev / f'baseline_{key}.json'))
                for name, key in [('Random','random'),('Oracle','oracle'),('初始 Actor','untrained')]]
    rows = list(baseline)
    for step in list(hval)[1:]:
        rows += [validation_row(f'DDPG {step:,}', pval[step]),
                 validation_row(f'DDPG+HER {step:,}', hval[step])]
    answer = '\n'.join(table_header + rows)

    final_step = cfg['diagnostic_steps']
    h, p = hval[final_step], pval[final_step]
    reached_target = h['final_success'] >= cfg['diagnostic_end_success_goal']
    improve_dist = p['median_min_mm'] - h['median_min_mm']
    improve_final = p['median_final_mm'] - h['median_final_mm']
    has_success = any(v['ever_success'] for step, v in hval.items() if step)
    holding_checkpoints = sum(v['hold_last5'] > 0 for step, v in hval.items() if step)
    has_hold = holding_checkpoints > 0
    first_steps = [row['first_success_step'] for row in h['rows'] if row['ever_success']]
    onset = f'20,000 步检查点首次达标步数中位数为 {median(first_steps):g} 步，范围 {min(first_steps)}–{max(first_steps)} 步。' if first_steps else '20,000 步检查点未记录首次达标。'
    paired = list(zip(h['rows'], p['rows']))
    closer_final = sum(new['final_error_mm'] < old['final_error_mm'] for new,old in paired)
    held_just_by_her = sum(new['hold_last5'] and not old['hold_last5'] for new,old in paired)
    if reached_target:
        rec = '建议将仓库 DDPG+HER 作为后续正式训练的优先方案，按冻结设置先完成多种子验证。'
    elif has_success:
        rec = '建议将 DDPG+HER 保留为候选方案，在原计划 100,000 步上限内进一步确认成功率与稳定性。'
    elif max(improve_dist, improve_final) >= 5:
        rec = '有距离改善信号，建议先检查达标与保持的失败布局。若延长训练，沿用原计划 100,000 步上限并保留对照。'
    else:
        rec = '建议暂停扩大预算，先复核目标重标记、归一化统计和仓库训练入口的配置差异。'

    def hit(s):
        first = s['first_success_reward_step']
        return f'第 {first:,} 步' if first else '未出现'

    recovered = bool(her.get('wall_seconds_estimated'))
    wall_value = f"{her['wall_seconds']:.1f}" + ('（文件时间差估计）' if recovered else '')
    persistence = ('20,000 步训练及四次验证完成后，继承的保存函数写出了原始轨迹，但在导出纯 DDPG 的空索引列表时报错。'
                   '从原始轨迹和冻结随机流重建了 HER 索引，全部优化批次计数与原日志一致，归一化统计与四个实际模型完全一致。'
                   '训练与验证数据取自原运行，恢复期间没有重跑训练。后续复跑入口已修正写盘。'
                   ' [恢复记录](logs/seed_71251/persistence_recovery.json)\n\n' if recovered else '')

    (HERE / 'HER_DIAGNOSTIC_REPORT.md').write_text(f'''# 1B-HER 诊断实验报告

种子 {her['seed']} 实际完成 {her['environment_steps']:,} 步真实交互、{len(htrain)} 个回合。Actor 和 Critic 各实际更新 {her['actor_updates']:,} 次。原始 1B 网络参数哈希为 {her['initial_weights_sha256']}，32 个模型张量、初始归一化和固定输入动作一致。前 {her['warmup_identical_steps']:,} 步全字段逐项匹配，400 个训练和 30 个验证布局分别在两方案间逐一匹配。

预检由 {preflight['real_interaction_steps']} 步 PyBullet 交互生成 {preflight['batch_size']:,} 个抽样，其中 {preflight['relabeled']:,} 次重标记、{preflight['relabeled_reward_zero']:,} 个重标记奖励为 0，原始任务真实成功 {preflight['native_success']} 步。预检轨迹由单独进程生成，未入训练池。正式回放的全部采样索引通过离线复核，重标记目标来自同回合未来真实状态，状态、动作、下一状态与超时语义由在线断言校验，保存的原始目标和奖励通过距离阈值复核。

| 指标 | 纯 DDPG | DDPG+HER |
|---|---:|---:|
| 真实环境训练步数 | {pure['environment_steps']:,} | {her['environment_steps']:,} |
| Actor／Critic 各自更新 | {pure['actor_updates']:,} | {her['actor_updates']:,} |
| 首次原目标成功奖励 | {hit(pure)} | {hit(her)} |
| 原目标真实成功转移 | {pure['success_transitions']:,} | {her['success_transitions']:,} |
| 原目标成功转移占比 | {pure['success_transitions']/pure['environment_steps']:.3%} | {her['success_transitions']/her['environment_steps']:.3%} |
| 原目标任一步成功回合 | {sum(row['ever_success'] for row in ptrain)} | {sum(row['ever_success'] for row in htrain)} |
| 原目标末步成功回合 | {sum(row['final_success'] for row in ptrain)} | {sum(row['final_success'] for row in htrain)} |
| 原目标平均训练回报 | {mean(row['episode_return'] for row in ptrain):.3f} | {mean(row['episode_return'] for row in htrain):.3f} |
| 训练环节速度（步/秒） | {pure['training_steps_per_second']:.2f} | {her['training_steps_per_second']:.2f} |
| 含验证总耗时（秒） | {pure['wall_seconds']:.1f} | {wall_value} |
| 训练进程峰值内存（MiB） | {pure['peak_rss_mib']:.0f} | {her['peak_rss_mib']:.0f} |

优化器总抽样 {samples['batch_size']:,} 次，重标记 {samples['relabeled']:,} 次（{percent(samples['relabeled'],samples['batch_size'])}），其中重标记奖励为 0 的有 {samples['relabeled_reward_zero']:,} 次（占重标记样本 {percent(samples['relabeled_reward_zero'], samples['relabeled'])}）。按原目标复算时，整个优化器抽样中有 {samples['original_target_zero']:,} 次奖励为 0（含重复抽样）。归一化另外抽样 {samples['normalization_draws']:,} 次，其中 {samples['normalization_relabeled']:,} 次重标记，{samples['normalization_relabeled_reward_zero']:,} 个重标记奖励为 0。抽样计数独立于真实环境步数和实际成功率。

在第 {samples['first_update']['step']:,} 个真实环境步完成后的第一个优化批次，{samples['first_update']['original_target_zero']}/{samples['first_update']['batch_size']} 个样本的原目标奖励为 0，{samples['first_update']['relabeled_reward_zero']} 个重标记样本得到奖励 0。这个批次显示了 HER 如何在原目标成功稀少时为 Critic 提供可达目标样本。

{persistence}新增代码集中在 1B-HER。train_her.py 沿用 1B 训练循环，接入仓库回合缓冲和归一化更新。her_replay.py 提供回合格式转换、独立抽样随机流及逐样本核对，preflight.py 做小规模实测。evaluate_her.py 复用 1B 独立评估器，只公开验证集入口。EXPERIMENT_CONFIG.json 增加 future、k=4 和预检设置，保留匹配预算和 DDPG 超参数。仓库代码、任务和 1A、1B 原始产物均保持原样。

DDPG+HER 的四次验证共 6,000 个真实交互步，全部独立于训练。网络权重、归一化和固定输入动作经独立评价器复核，评价期间禁用噪声、优化、回放写入和 Oracle。详见 [对照报告](COMPARISON_REPORT.md)。
''')

    (HERE / 'COMPARISON_REPORT.md').write_text(f'''# 纯 DDPG 与 DDPG+HER 对照分析

任务为 NeedleReachRL-v0，所有表中数据来自同一批 30 个独立验证布局。末步为仓库主成功口径，末五步表示每步均在 5 mm 阈值内。训练步数相同，验证及可视化录制的交互单独计量。

{answer}

20,000 步 DDPG+HER 相对纯 DDPG 的中位最近距离与中位最终距离，按纯 DDPG 减去 DDPG+HER 计算，分别为 {improve_dist:+.2f} mm 和 {improve_final:+.2f} mm。正数表示距离减小。在逐布局比较中，DDPG+HER 最终误差更小的有 {closer_final}/30，只有 DDPG+HER 在末五步均达标的有 {held_just_by_her}/30。{onset}单种子结果同时反映回放和仓库归一化抽样流程的变化。

[学习与距离对照曲线](figures/ddpg_her_comparison.png) · [三种成功口径曲线](figures/validation_success.png) · [视频对应布局的原始目标误差](figures/matched_layout_distance.png)
''')

    (HERE / 'FINAL_ACCEPTANCE.md').write_text(f'''# 1B-HER 阶段诊断结论

**{'达到' if reached_target else '未达到'}初步诊断性能目标。原阶段 1B 正式状态仍为 PARTIAL。**

本轮执行了源码核查、真实 HER 预检，以及种子 71251 的 20,000 步匹配诊断。最后模型的独立验证任一步成功 {h['ever_success']}/30，末步成功 {h['final_success']}/30，末五步保持 {h['hold_last5']}/30。共 {holding_checkpoints}/{len(hval)-1} 个训练检查点观察到末五步保持。初步目标为末步 27/30。

{rec}本轮止于 20,000 步，未执行额外正式训练、封存测试或 NeedlePick。

正式 1B 验收还需在冻结配置下完成至少三个独立训练种子、仅按验证结果选模型，并在新进程中对每个模型测试 100 个封存布局。每个正式模型需达到末步至少 90/100，还需完成与随机策略、内置脚本和各自初始 Actor 的同布局比较及跨种子统计。

[预检与训练数据](HER_DIAGNOSTIC_REPORT.md) · [逐节点对比](COMPARISON_REPORT.md) · [复现命令](README.md)
''')
    dump(HERE / 'evaluation/comparison_summary.json', dict(her=her, pure_ddpg=pure, samples=samples,
        her_validation={str(k):{key:v[key] for key in (*METRICS,'median_min_mm','median_final_mm')} for k,v in hval.items()},
        pure_validation={str(k):{key:v[key] for key in (*METRICS,'median_min_mm','median_final_mm')} for k,v in pval.items()},
        diagnostic_target_met=reached_target, any_checkpoint_holds=has_hold, training_status='PARTIAL'))


def main():
    cfg = read_json(CFG)
    her, pure, htrain, ptrain, samples, preflight = load_experiment(cfg)
    hval, pval = load_validation(cfg)
    curve(cfg, htrain, ptrain, hval, pval)
    selection = choose_videos(hval)
    plot_matched_layout(selection, hval, pval)
    write_reports(cfg, her, pure, htrain, ptrain, samples, preflight, hval, pval)
    print('Verified original-goal rewards, all optimizer and normalizer draws, and matched validation trajectories.')


if __name__ == '__main__':
    main()
