from pathlib import Path
from statistics import median
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path('evaluation')
def read(name):
    return json.loads((base/name).read_text())
def group(kind, horizon, first, count):
    return [read(f'{kind}_{horizon}_{seed}.json') for seed in range(first,first+count)]
raw=group('random',50,660001,8)
long=group('random',150,660001,8)
org=group('org',50,660001,8)
test=group('org',50,670001,30)
fixed=group('fixed',50,660001,1)
contact=read('scene_contacts.json')
groups={'随机 RL · 50 步':raw,'随机 RL · 150 步诊断':long,'原仓库 org · 同种子':org,'原仓库 org · 新布局':test,'固定布局 Oracle':fixed}
stages=['approach','aligned','close_contact','grasped','lifted','stable']
lines=[]
for label,data in groups.items():
    counts=[sum(d['stages'][key] for d in data) for key in stages]
    counts.insert(-1,sum(d['final_native'] for d in data))
    unique=len({d['layout']['signature'] for d in data})
    assert unique==len(data)
    lines.append('| '+' | '.join(map(str,[label,len(data),unique,*counts,round(median(d['final_mm'] for d in data),2)]))+' |')
table='\n'.join(lines)
score=sum(r['stages']['stable'] for r in test)
assert {r['layout']['signature'] for r in test}.isdisjoint(r['layout']['signature'] for r in org)
fields=['group','seed','signature','needle_world','needle_yaw_rad','goal_world','last_native','complete']
with (base/'layouts.csv').open('w') as f:
    w=csv.writer(f);w.writerow(fields)
    for label,data in groups.items():
        for r in data:
            w.writerow([label,r['seed'],r['layout']['signature'],r['layout']['needle_position'],r['needle_yaw_after_reset_rad'],r['layout']['desired_goal'],r['final_native'],r['stages']['stable']])
def note(name,body):Path(name+'.md').write_text(body)
note('RANDOM_LAYOUT_EVALUATION',f'''# 多布局 Oracle 评价

| 任务与预算 | 轮数 | 独特布局 | 接近 | 参考对准 | 闭爪双指接触 | 固定约束 | 抬升 | 原生末步 | 末五步完整保持 | 最终误差中位数 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

预先指定 660001–660008 用于复核，670001–670030 用于正常运行入口的 30 布局验证，均包含全部抽样。150 步诊断重复原 8 个布局，前 50 步轨迹逐帧比对相同。表中接近为进入距参考点 8 mm 内，对准为进入 4 mm 内且相对偏航误差不超过 15°。闭爪双指接触、固定约束、抬升超过 5 mm 统计回合内曾经发生。完整保持要求末五步逐步满足原生达标、真实约束、闭爪及至少一指接触。

每轮重新构造环境，初始激活值 −1 且约束为空。在 org 成功回合 670001 后另测原生 reset，激活／约束前后为 {test[0]['reset_probe']}，其中 None 表示无约束。因此下一次收集应沿用独立实例或已有的激活后重建机制。 [布局、针位姿与目标](evaluation/layouts.csv)
''')
fail=[]
for r in raw:
    w=[x['pre'] for x in r['trace'] if x['pre']['wp']==1]
    ct=sum(any(p['body']=='tray' and p['robot_link'] in (6,7) for p in x['contacts']) for x in contact[str(r['seed'])] if x['wp']==1)
    fail.append(f"| {r['seed']} | {len(w)} | {min(y['xyz_error_mm'] for y in w):.3f} | {sum(y['pos_ok'] for y in w)} | {sum(y['yaw_ok'] for y in w)} | {ct} |")
failtable='\n'.join(fail)
last={r['trace'][-1]['pre']['wp'] for r in long}
note('ORACLE_FAILURE_ANALYSIS',f'''# 第二个航点的推进失败

原 8 个种子的重跑与 2D 的初始状态、动作、奖励及逐步物理记录全部相同；8/8 均完成 WP0。WP1 仍要求张爪，在这一航点的所有决策中位置条件一次也未满足。偏航条件间歇满足。两个布尔值须在同一决策同时为真才会推进到 WP2，所以没有闭爪动作。下表按执行动作前的状态复算门槛，托盘接触按该步动作执行后的物理查询统计。

| 种子 | WP1 决策步 | WP1 最小位置误差 mm | 位置达标步 | 偏航达标步 | WP1 指尖触盘步 |
|---|---:|---:|---:|---:|---:|
{failtable}

8 个布局都出现指尖接触托盘，说明下降过程中存在实际物理干涉。接触记录支持继续调查器械指尖与下降高度的几何关系，尚不足以把某一 URDF 或控制参数定为唯一根因。放宽到 150 步仍有 {sum(r['trace'][-1]['pre']['wp']==1 for r in long)}/8 停在 WP1，完整保持 {sum(r['stages']['stable'] for r in long)}/8。若必须保留此变体，后续需单独复核其抓取参考点、器械几何及目标高度，预计需 1–2 个工作日定位；控制逻辑修改须另行决定。

几何参考对准以针旁参考点、4 mm 和 15°评价，航点推进则以当前世界航点为目标，按 0.1 mm 和 0.01 rad 判断。日志区分控制前门槛和动作后接触。 [接触明细](evaluation/scene_contacts.json) · [代表失败轨迹](evaluation/random_50_660001.json) · [失败视频](videos/random_50_660001.mp4)
''')
fig,ax=plt.subplots(2,1,figsize=(7,5.3),sharex=True,layout='constrained')
for series,label in [(raw[0],'Random RL (660001)'),(org[0],'Repository org (660001)')]:
    trace=[x['pre'] for x in series['trace'] if x['pre']['wp'] is not None]
    ax[0].semilogy(range(1,len(trace)+1),[max(x['xyz_error_mm'],1e-6) for x in trace],label=label)
    ax[1].step(range(1,len(trace)+1),[x['wp'] for x in trace],where='post',label=label)
ax[0].axhline(.1,ls=':',c='black',label='Position threshold')
ax[0].set_ylabel('Active waypoint error (mm)')
ax[1].set(xlabel='Oracle decision step',ylabel='Active waypoint',yticks=[0,1,2,3],xlim=(1,50))
ax[0].legend();ax[1].grid(alpha=.25);ax[0].grid(alpha=.25)
for ext in ('pdf','png'): fig.savefig('figures/waypoint_comparison.'+ext,dpi=190)
print('org formal',score,len(test))
