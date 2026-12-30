from pathlib import Path
import json,statistics,sys
from common import digest,dump
cfg=Path('configs/protocol.json')
protocol=json.loads(cfg.read_text())
labels=('random','oracle','untrained')
rows={k:json.loads(Path('evaluation/baseline_'+k+'.json').read_text()) for k in labels}
layout={k:[r['layout']['signature'] for r in v['rows']] for k,v in rows.items()}
assert all([r['seed'] for r in v['rows']]==protocol['validation_seeds'] for v in rows.values())
assert len(set(layout['oracle']))==30 and all(x==layout['oracle'] for x in layout.values())
assert not set(protocol['validation_seeds']) & set(protocol['test_seeds'])
passed=rows['oracle']['ever_success']>=protocol['oracle_gate']
dump(Path('evaluation/baseline_gate.json'),{'passed':passed,'protocol_sha256':digest(cfg),'unique_paired_layouts':30,'oracle_required':protocol['oracle_gate'],'oracle_success':rows['oracle']['ever_success']})
text=['# 1B 验证集基线','',f'Oracle 门槛 {protocol["oracle_gate"]}/30，实际 {rows["oracle"]["ever_success"]}/30，结果 {"通过" if passed else "未通过"}。三组对应种子逐一匹配；实际初始状态签名均一致，组内 30 个布局各不相同。','',
'| 策略 | 任一步成功 | 最后一步成功 | 末五步保持 | 平均回报 | 中位最小距离 mm | 中位最终距离 mm |','|---|---:|---:|---:|---:|---:|---:|']
for key,v in rows.items():text.append('| {} | {}/30 | {}/30 | {}/30 | {:.2f} | {:.2f} | {:.2f} |'.format(key,v['ever_success'],v['final_success'],v['hold_last5'],statistics.mean(r['episode_return'] for r in v['rows']),v['median_min_mm'],v['median_final_mm']))
text.extend(['','每组执行 1,500 次真实环境交互，共 4,500 步。逐回合初始状态、动作轨迹、首次达标和误差在 `evaluation/baseline_*.json`。终测集合未用于基线筛选。'])
Path('BASELINE_REPORT.md').write_text('\n'.join(text)+'\n'); print(text[-1]);sys.exit(0 if passed else 2)
