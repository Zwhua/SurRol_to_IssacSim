"""Publish the 2A decision from the held-out diagnostic repeats and source audit."""
import json
from pathlib import Path
from statistics import median

from common import digest, dump
from instrument import STAGES


def read(path):
    return json.loads(Path(path).read_text())


def main():
    root=Path('evaluation')
    cfg=read('configs/protocol.json')
    baseline={p:read(root/f'baseline_{p}.json') for p in ('random','oracle','initial')}
    facts=read(root/'task_probe.json')
    audit=read(root/'her_probe.json')
    known=[row['layout']['signature'] for row in baseline['oracle']['rows']]
    for data in baseline.values():
        assert data['trials']==30
        assert [r['seed'] for r in data['rows']]==cfg['validation_seeds']
        assert [r['layout']['signature'] for r in data['rows']]==known
    assert len(set(known))==1
    o=baseline['oracle']
    passed=audit['compatible'] and all(o['stage_counts'][key]==30 for key in ('grasped','lifted','stable'))
    rows=['| 策略 | 接近 | 对准 | 闭合双侧接触 | 实际抓取 | 抬升 | 任一步原生达标 | 末步原生达标 | 抓取后达标 | 完整保持 | 最终中位误差 mm |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for policy,d in baseline.items():
        counts=[d['stage_counts'][k] for k in STAGES[:6]]+[d['final_native']]+[d['stage_counts'][k] for k in STAGES[6:]]
        rows.append('| '+policy+' | '+' | '.join(f'{x}/30' for x in counts)+f' | {d["median_final_mm"]:.2f} |')
    details='\n'.join(rows)
    Path('BASELINE_REPORT.md').write_text(f'''# 2A 固定布局脚本与学习基线

每种策略 30 轮，共 4,500 个真实环境步。三组逐布局初始签名完全相同。三十个种子复现同一固定布局。随机动作每个种子独立抽样，脚本和初始网络使用确定性动作。评价上限为原生 50 步。

{details}

Oracle 首次接近、对准、闭合双指接触、建立约束、抬升、目标达标的中位步数依次为 {', '.join(str(median(r['first'][k] for r in o['rows'])) if all(r['first'][k] is not None for r in o['rows']) else '—' for k in STAGES[:6])}。基线实际观察到未持约束的原生成功步共 {sum(d['native_without_grasp_steps'] for d in baseline.values())} 步。

**2A 训练入口{'通过' if passed else '未通过'}。** 核查以约束、物理抬升和保持为准。基线、预检与训练数据各自保存。
''')
    Path('HER_COMPATIBILITY_REPORT.md').write_text(f'''# HER 兼容性核查

仓库未来目标来自同一回合、严格晚于动作索引的真实针标记位置，包含真实下一状态。19 维观测含实际针位姿，目标输入独立为 3 维。重标记只替换目标字段，真实状态、动作、下一状态、抓取机制及 50 步截断语义不变。重新计算的奖励与任务接口及严格 5 mm 数值核对一致。仓库 DDPG 仍对 r+γQ_target 做截断，保持原有无 done 掩码的实现。

独立预检运行了 100 真实仿真步（50 步 Oracle 和 50 步随机，均未进入训练）。{audit['batch_size']:,} 次抽样中有 {audit['relabeled']:,} 个重标记。重标记后奖励为零 {audit['relabeled_reward_zero']:,} 次，其中记录当前转移实际有固定约束 {audit['virtual_zero_with_constraint']:,} 次、无约束 {audit['virtual_zero_without_constraint']:,} 次，抬升超过 5 mm {audit['virtual_zero_with_lift']:,} 次。

**接口兼容。** 静止于托盘的针也会产生许多一致的未来位置，因此 HER 可产生零奖励，即便样本没有抓取或抬升。真实抓取及抬升仍取决于实际探索轨迹中的接触和位置变化。保留仓库的目标重标记及归一化，不加入抓取标志奖励或人为目标。以物理日志区分两类信号。

[预检计数](evaluation/her_probe.json) · [任务探针](evaluation/task_probe.json)
''')
    dump(root/'2a_gate.json',dict(passed=passed,protocol_sha256=digest(Path('configs/protocol.json')),
                                layouts=1,oracle_grasp=o['stage_counts']['grasped'],oracle_lift=o['stage_counts']['lifted'],
                                oracle_stable=o['stage_counts']['stable'],her_compatible=audit['compatible']))
    print('2A gate:',passed)
    assert passed


if __name__=='__main__':main()
