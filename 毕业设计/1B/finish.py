"""Build diagnosis reports using measured training and validation artifacts."""
from pathlib import Path
import json,math,statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import digest, dump

cfg=json.loads(Path('configs/protocol.json').read_text());seed=cfg['train_seeds'][0];name=f'seed_{seed}'
logs=Path('logs')/name;ckpts=Path('checkpoints')/name;ev=Path('evaluation')
read=lambda p:json.loads(p.read_text())
s=read(logs/'summary.json'); eps=[json.loads(l) for l in (logs/'episodes.jsonl').read_text().splitlines()];updates=[json.loads(l) for l in (logs/'updates.jsonl').read_text().splitlines()]
assert s['environment_steps']==cfg['diagnostic_steps'] and len(updates)==s['actor_updates']==s['critic_updates']
assert all(math.isfinite(v) for up in updates for v in up.values())
assert s['actor_updates']==(s['environment_steps']-cfg['warmup_steps'])//50*cfg['updates_per_episode']
assert s['protocol_sha256']==digest(Path('configs/protocol.json'))
lock=read(Path('configs/locked_sha256.json'));assert all(digest(Path(p))==h for p,h in lock.items())
train_layouts={r['initial']['signature'] for r in eps}
vals=[(step,read(ev/f'{name}_step_{step:06d}.json')) for step in range(cfg['checkpoint_interval'],s['environment_steps']+1,cfg['checkpoint_interval'])]
bases={label:read(ev/f'baseline_{label}.json') for label in ('random','oracle','untrained')};initial=bases['untrained']
val_layouts=[r['layout']['signature'] for r in initial['rows']];assert len(set(val_layouts))==30 and not train_layouts & set(val_layouts)
assert all([r['layout']['signature'] for r in z['rows']]==val_layouts for _,z in vals)
assert not set(r['seed'] for r in eps) & set(cfg['test_seeds']+cfg['validation_seeds'])
with np.load(logs/'online_replay.npz',allow_pickle=False) as data:
 assert len(data['r'])==s['environment_steps'] and all(np.isfinite(data[k]).all() for k in data.files)
 assert np.array_equal(data['r'],data['native_success']-1)
 hits=np.flatnonzero(data['native_success'])
 assert (int(hits[0])+1 if len(hits) else None)==s['first_success_reward_step'] and len(hits)==s['success_transitions']
 hit_episodes=np.unique(data['episode_seed'][hits]).size
 first_hit_round=int(data['episode_step'][hits[0],0]) if len(hits) else None
 trunc=np.flatnonzero(data['dones']);assert np.array_equal(trunc,np.arange(49,len(data['r']),50))
 assert np.array_equal(data['time_limit'],data['dones'])
 idx=np.load(logs/'sample_indices.npy',allow_pickle=False);assert idx.shape==(len(updates),cfg['batch_size']) and idx.min()>=0
 assert all(row.max()<u['step'] for row,u in zip(idx,updates))
 sampled_hits=int(np.count_nonzero(data['native_success'][idx]))
 hit_blocks=np.bincount(hits//cfg['checkpoint_interval'],minlength=len(vals)).tolist()
 final_xyz_actions=np.asarray(data['actions'][-5000:,:3])
 final_xyz_noise=np.asarray(data['exploration_delta'][-5000:,:3])
 last_action_mean=float(np.abs(final_xyz_actions).mean())
 last_noise_mean=float(np.abs(final_xyz_noise).mean())
improved=vals[-1][1]['ever_success']>0 or sum(initial['median_min_mm']-v['median_min_mm']>=5 for _,v in vals)>=2
stop=not len(hits) or not improved
best_step,_=max(vals,key=lambda x:(x[1]['final_success'],x[1]['ever_success'],x[1]['hold_last5'],-x[1]['median_final_mm'],-x[0]))
final=vals[-1][1]
def select_example(success):
 for step, result in reversed(vals):
  matches=[r for r in result['rows'] if r['final_success']==success]
  if matches:
   median=statistics.median(r['final_error_mm'] for r in matches)
   row=min(matches,key=lambda r:(r['hold_last5']!=success,abs(r['final_error_mm']-median)))
   return {'checkpoint':str(ckpts/f'step_{step:06d}.pt'),'step':step,'seed':row['seed']}
 return None

failure=select_example(False)
success=select_example(True)
example={'trained_failure':failure,'trained_success':success,'oracle_comparison_seed':(failure or success)['seed']}
dump(ev/'video_selection.json',example)

def table_line(label,v):
 return f'| {label} | {v["ever_success"]}/30 | {v["final_success"]}/30 | {v["hold_last5"]}/30 | {statistics.mean(r["episode_return"] for r in v["rows"]):.2f} | {v["median_min_mm"]:.2f} | {v["median_final_mm"]:.2f} |'
header='| 策略／训练步数 | 任一步成功 | 最后一步成功 | 末五步均达标 | 平均回报 | 中位最小距离 mm | 中位最终距离 mm |\n|---|---:|---:|---:|---:|---:|---:|'
table='\n'.join([header]+[table_line(k,v) for k,v in bases.items()]+[table_line(str(step),v) for step,v in vals])
changes=s['parameter_changes'];first=s['first_success_reward_step']; success_text=f'首次成功奖励出现在第 {first:,} 步（训练第 {(first-1)//50+1} 轮的第 {first_hit_round} 步）' if first else '全程未出现原生成功奖励，首次成功步数为空'
update_table='\n'.join(f'| {label} | '+ ' | '.join(f'{statistics.median(row[key] for row in segment):.4f}'
    for key in ('actor_loss','critic_loss','critic_q','critic_target_q'))+' |'
    for label,segment in (('前 200 次更新',updates[:200]),('后 200 次更新',updates[-200:])))
Path('TRAINING_REPORT.md').write_text(f'''# 1B 纯 DDPG 诊断训练

**种子 {seed} 实际完成 {s['environment_steps']:,} 步真实训练。** Actor 和 Critic 各更新 {s['actor_updates']:,} 次，分别有 {changes['actor']:,} 和 {changes['critic']:,} 个参数变化。入口沿用 SurRoL 与仓库 DDPG，任务、物理、奖励和学习更新未改动。1B 使用 1A 的在线缓冲、首批损失核查和检查点序列化。

{success_text}。成功转移 {s['success_transitions']:,}/{s['environment_steps']:,}，分布在 {hit_episodes} 个训练回合。训练初始签名 {len(train_layouts)} 个，验证初始签名 30 个，两集合签名交集为空。训练环节耗时 {s['training_seconds']:.1f} 秒，约 {s['training_steps_per_second']:.2f} 步/秒，含验证总耗时 {s['wall_seconds']:.1f} 秒，训练进程峰值内存 {s['peak_rss_mib']:.0f} MiB。

{table}

基线和四次验证共执行 10,500 步（九十轮基线和一百二十轮验证）；训练步数单独计量。验证集用于诊断及排序，排序首位检查点为 {best_step:,} 步，最终测试集尚未运行。随机组和 Oracle 各为对照，视频另计。一手记录在 `logs/{name}`、`checkpoints/{name}` 和 `evaluation/`。

| 更新区间 | Actor 损失中位数 | Critic 损失中位数 | Q 中位数 | 目标 Q 中位数 |
|---|---:|---:|---:|---:|
{update_table}

[诊断学习曲线](figures/learning_diagnostic.png)
''')
warm=[r for r in eps if r['step']<=cfg['warmup_steps']];later=eps[-100:]
initial_dist=statistics.median(r['initial_mm'] for r in eps);warm_min=statistics.median(r['min_mm'] for r in warm);last_min=statistics.median(r['min_mm'] for r in later)
nearest=min((row['min_error_mm'],step,row['seed']) for step,result in vals for row in result['rows'])
random_min=bases['random']['median_min_mm']
validation_count=final['trials']
p=final['final_success']/validation_count
z=1.959963984540054
denominator=1+z*z/validation_count
center=(p+z*z/(2*validation_count))/denominator
radius=z*math.sqrt(p*(1-p)/validation_count+z*z/(4*validation_count**2))/denominator
interval=f'{max(0,center-radius):.1%}–{min(1,center+radius):.1%}'
Path('FAILURE_ANALYSIS.md').write_text(f'''# 诊断与停止依据

- **任务可达性**。Oracle 同一批验证布局成功 {bases['oracle']['ever_success']}/30，末五步保持 {bases['oracle']['hold_last5']}/30。任务目标和 5 mm 判据在现有控制流程下可达到。
- **探索与奖励**。训练初始误差中位数 {initial_dist:.2f} mm，预热回合最小误差中位数 {warm_min:.2f} mm，末 100 个训练回合为 {last_min:.2f} mm。四个 5,000 步区间的成功转移计数依次为 {', '.join(map(str,hit_blocks))}，更新批次的抽样记录里共出现成功样本 {sampled_hits:,}/{idx.size:,} 次（含重复抽样）。最后 5,000 步 XYZ 三个分量的动作平均绝对值为 {last_action_mean:.3f}，加噪裁剪后相对无噪动作的平均绝对差为 {last_noise_mean:.3f}，两者单位均为归一化动作值。奖励、有限数值和 50 步截断均通过逐步核对。
- **误差与成功的区别**。验证中位最小误差由初始模型的 {initial['median_min_mm']:.2f} mm 变为 20,000 步时的 {final['median_min_mm']:.2f} mm，随机基线为 {random_min:.2f} mm。所有学习检查点的单轮最近距离为 {nearest[0]:.2f} mm，出现在 {nearest[1]:,} 步检查点的场景 {nearest[2]}。20,000 步验证任一步达标 {final['ever_success']}/30，末五步均达标 {final['hold_last5']}/30。最终测试集保持封存。
- **诊断上限判定**。成功经验条件{'满足' if len(hits) else '未满足'}，可解释改善条件{'满足' if improved else '未满足'}。{'本轮在诊断节点停止扩量。' if stop else '已达到冻结协议的继续实验门槛。本轮完成优先指定的 1B-1 和 1B-2，未进入正式实验。'}

文件夹 `videos/` 保存 DDPG 与同布局 Oracle 的对照。`training_first_hit_replay.mp4` 重放含探索噪声的原始训练动作，对应首次成功奖励。独立验证的成功计数见 [训练报告](TRAINING_REPORT.md)。
''')
status='FAIL（20,000 步诊断停止，学习门槛未达到）' if stop else 'PARTIAL（诊断通过，正式多种子及终测未完成）'
Path('FINAL_ACCEPTANCE.md').write_text(f'''# 1B 验收结论

**{status}。** 诊断通过指达到继续实验门槛，正式学习效果按三种子独立终测验收。

1. 实际完成验证集三组基线、单种子诊断训练及每 5,000 步一次的独立验证。
2. 使用原任务、物理、奖励和仓库 DDPG，HER、BC、示范均关闭。Oracle 仅用于脚本对照。
3. 训练环境交互 {s['environment_steps']:,} 步，Actor 与 Critic 各 {s['actor_updates']:,} 次更新。
4. {success_text}。
5. 验证中位最小误差从初始模型 {initial['median_min_mm']:.2f} mm 到 20,000 步时的 {final['median_min_mm']:.2f} mm。可解释改善门槛{'达到' if improved else '未达到'}。
6. 已运行诊断种子 {seed}。20,000 步独立验证任一步达标 {final['ever_success']}/30，末步达标 {final['final_success']}/30，末步比例的 Wilson 95% 区间为 {interval}（单模型验证集）。正式三种子各 100 次独立终测尚未执行。
7. 验证集 Random 末步达标 {bases['random']['final_success']}/30，Oracle {bases['oracle']['final_success']}/30，初始 Actor {initial['final_success']}/30，诊断 DDPG {final['final_success']}/30。
8. 1B 的正式三种子及每模型 ≥90/100 的通过条件尚未达成。当前不具备进入 NeedlePick 正式训练的条件。

复现入口：`bash 1B/run_diagnostic.sh`（已存在的种子目录保留，复跑前应把旧结果另存，避免覆盖）。
''')

steps=np.array([r['step'] for r in eps]);x=[0]+[n for n,_ in vals];series=[initial]+[v for _,v in vals]
fig,axes=plt.subplots(2,2,figsize=(10.4,6.6),constrained_layout=True)
axes[0,0].plot(steps,[r['episode_return'] for r in eps],linewidth=1,color='#225a97');axes[0,0].set(ylabel='Episode return',title='Training return')
axes[0,1].plot(steps,[r['buffer_success_ratio']*100 for r in eps],linewidth=1,color='#007b76');axes[0,1].set(ylabel='Success transitions (%)',title='Replay success coverage')
axes[1,0].plot(x,[v['ever_success']/30*100 for v in series],marker='o',color='#225a97',label='Any step');axes[1,0].plot(x,[v['final_success']/30*100 for v in series],marker='s',linestyle='--',color='#c2671e',label='Last step');axes[1,0].axhline(bases['oracle']['final_success']/30*100,linestyle=':',color='#4d7c35',label='Oracle last step');axes[1,0].set(ylabel='Success (%)',title='Validation success',ylim=(-3,105));axes[1,0].legend()
axes[1,1].plot(x,[v['median_min_mm'] for v in series],marker='o',label='Median minimum');axes[1,1].plot(x,[v['median_final_mm'] for v in series],marker='s',label='Median final');axes[1,1].axhline(5,color='black',linestyle=':',label='Native threshold');axes[1,1].set(ylabel='Distance (mm)',title='Validation distance');axes[1,1].legend()
for ax in axes.flat:ax.set_xlabel('Training environment steps');ax.grid(alpha=.24)
fig.savefig('figures/learning_diagnostic.png',dpi=180);plt.close(fig)

reference = failure or success
policy_result = dict(vals)[reference['step']]
fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
for label, dataset in (('DDPG', policy_result), ('Oracle', bases['oracle']), ('Random', bases['random'])):
 row = next(item for item in dataset['rows'] if item['seed'] == reference['seed'])
 ax.plot([sample['step'] for sample in row['trace']],
         [sample['error_mm'] for sample in row['trace']], label=label)
ax.axhline(5, color='black', linestyle=':', label='Native 5 mm threshold')
ax.set(title=f"Validation layout {reference['seed']} | DDPG at {reference['step']:,} steps",
       xlabel='Control step', ylabel='Distance to target (mm)')
ax.grid(alpha=.24); ax.legend()
fig.savefig('figures/same_layout_distance.png', dpi=180); plt.close(fig)
print(status)
