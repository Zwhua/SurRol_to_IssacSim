"""Read archived evidence, recompute key results, and inventory the originals."""
from collections import Counter
from hashlib import sha256
from math import sqrt
from pathlib import Path
import csv,json,re

out=Path(__file__).resolve().parent
root=out.parent
stages=('1A','1B','1B-HER','1B-Final','2-NeedlePick','2C-NeedlePick-Demo','2-Final','2D-Checkpoint',
        '3A-RandomLayout','3B-RandomLayout-DDPGBC','3C-RandomLayout-Extension','3D-Final-Evaluation')
batch='非复现工作归档/实验与视频/多随机种子稳定性实验'
def read(name):return json.loads((root/name).read_text())
def checksum(path):
    dig=sha256()
    with path.open('rb') as src:
        for block in iter(lambda:src.read(1024*1024),b''):dig.update(block)
    return dig.hexdigest()

with (root/batch/'逐次结果.csv').open(encoding='utf-8-sig') as f:prior=list(csv.DictReader(f))
summary=read(batch+'/统计结果.json')
assert len(prior)==360 and len(summary)==18
for d in summary:
    trials=[r for r in prior if r['task']==d['task'] and r['source']==d['source']]
    assert len(trials)==20 and len({r['seed'] for r in trials})==20
    for col in ('sequence_complete','full_success','hold_success','release_stable'):
        if d[col] is not None:assert sum(r[col]=='True' for r in trials)==d[col]['count'],(d['task'],col)

reach=read('1B-Final/evaluation/results.json')
assert reach['pass_formal']
for seed in (71254,71255,71256):
    d=read(f'1B-Final/evaluation/test_trained_{seed}.json')
    assert d['trials']==d['unique_layouts']==d['final_success']==d['hold_last5']==100
fixed=read('2-Final/evaluation/results.json')
assert fixed['status']=='PARTIAL' and fixed['actual_layouts']==1
assert [fixed['test'][f'ddpgbc_{s}']['stage_counts']['stable'] for s in (72411,72412,72413)]==[100,100,0]
assert read('2D-Checkpoint/evaluation/results.json')['status']=='PASS'
for point,n in [(15000,30),(20000,0)]:
    r=read(f'2D-Checkpoint/evaluation/historical_{point}.json')
    assert r['trials']==30 and r['unique_layouts']==1 and sum(v['stages']['stable'] for v in r['rows'])==n
assert read('3B-RandomLayout-DDPGBC/evaluation/results.json')['score']==11
proof=read('3C-RandomLayout-Extension/evaluation/prefix_verification.json')
assert proof['exact'] and proof['point']==20000
assert read('3C-RandomLayout-Extension/evaluation/results.json')['scores']['30000']==14
freeze=read('3D-Final-Evaluation/MODEL_FREEZE_MANIFEST.json')
sealed=read('3D-Final-Evaluation/TEST_LAYOUT_MANIFEST.json')
train_sets=read('3C-RandomLayout-Extension/configs/development_layouts.json')
sig={r['signature'] for r in sealed['layouts'].values()}
assert len(sig)==100
assert all(sig.isdisjoint({x['signature'] for x in group.values()}) for group in train_sets.values())
for model in freeze['models'].values():
    path=(root/'3D-Final-Evaluation'/model['path']).resolve()
    assert checksum(path)==model['sha256']
assert checksum(root/'3D-Final-Evaluation/TEST_LAYOUT_MANIFEST.json')==freeze['layout_manifest_sha256']

counts={}
for policy in ('random','oracle','initial','trained'):
    d=read(f'3D-Final-Evaluation/evaluation/{policy}.json')
    assert [r['seed'] for r in d['rows']]==sealed['seeds']
    for row in d['rows']:
        assert row['layout']==sealed['layouts'][str(row['seed'])]
        trace=row['trace']
        assert len(trace)==50 and all(v['constraint_matches'] for v in trace)
        for v in trace:
            assert v['reward']==int(v['goal_mm']<5)-1
            assert v['physical_constraint_ids']==([] if v['constraint'] is None else [v['constraint']])
        complete=any(v['grasped'] for v in trace) and any(v['lift_mm']>5 for v in trace) and all(
            v['goal_mm']<5 and v['physical_constraint_ids'] and v['close'] and any(v['finger_counts'])
            for v in trace[-5:])
        assert row['stages']['stable']==complete
    counts[policy]=sum(row['stages']['stable'] for row in d['rows'])
assert counts==dict(random=0,oracle=100,initial=0,trained=50)
z=1.95996398454
p=counts['trained']/100
denom=1+z*z/100
mid=(p+(z*z)/200)/denom
half=z*sqrt(p*(1-p)/100+z*z/40000)/denom
assert [round(v*100,1) for v in (mid-half,mid+half)]==[40.4,59.6]

with (out/'EXPERIMENT_MASTER_TABLE.csv').open(encoding='utf-8-sig') as f:
    master=list(csv.DictReader(f))
for r in master:assert (out/r['证据']).is_file(),r['证据']
steps=[sum(int(r[k] or 0) for r in master) for k in ('实际执行在线步','计入去重在线步')]
assert steps==[333500,311700]
extensions={'.md','.py','.sh','.json','.csv','.jsonl','.pt','.pdf','.png','.mp4','.npz','.npy','.gz','.docx','.txt'}
stage_counts=Counter()
freeze_checks=[]
archive=[*stages,'SurRoL_output_video',batch,'非复现工作归档/Direction_A/第一阶段_失败基线审计','paper']
with (out/'ARTIFACT_INVENTORY.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['原目录','相对于汇总目录的路径','类型','字节数','SHA-256'])
    for stage in archive:
        for path in sorted((root/stage).rglob('*')):
            rel=path.relative_to(root/stage)
            if any(part.startswith('.') for part in rel.parts) or not path.is_file() or path.suffix.lower() not in extensions:continue
            w.writerow([stage,'../'+path.relative_to(root).as_posix(),path.suffix,path.stat().st_size,checksum(path)])
            stage_counts[stage]+=1
for stage in stages:
    for name in ('configs/locked_sha256.json','locked_sha256.json'):
        f=root/stage/name
        if not f.is_file():continue
        d=json.loads(f.read_text())
        if not all(isinstance(v,str) and len(v)==64 for v in d.values()):continue
        differences=[]
        for filename,h in d.items():
            p=root/stage/filename
            if not p.is_file() or checksum(p)!=h:differences.append(filename)
        freeze_checks.append(dict(stage=stage,manifest=name,entries=len(d),differences=differences))
result=dict(script_rows=len(prior),script_tasks=len(summary),master_rows=len(master),steps_executed=steps[0],
            steps_after_exact_prefix_dedup=steps[1],sealed_trials=400,sealed_control_steps=20000,
            sealed_complete=counts,trained_wilson=[mid-half,mid+half],verified_stage_freeze_manifests=freeze_checks,
            original_artifact_count=sum(stage_counts.values()),original_artifact_counts=stage_counts)
(out/'AUDIT_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
for f in out.rglob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        if not re.match(r'https?://',link):assert (f.parent/link).exists(),(f.name,link)
print('Verified',len(master),'table rows,',sum(stage_counts.values()),'archived files, and',len(freeze_checks),'source manifests.')
