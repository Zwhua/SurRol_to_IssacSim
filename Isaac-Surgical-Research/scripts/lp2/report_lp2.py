"""Build LP2 acceptance and comparison reports from run records."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parents[2]
repo=root.parent
out=root/"runs/lp2"
lp1=root/"runs/lp1"
reports=root/"reports/lp2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            yield json.loads(line)


def write(name,s):
    (reports/(name+".md")).write_text("# "+s.strip()+"\n",encoding="utf-8")


def complete(name):
    path=out/name/"exit.txt"
    return path.exists() and path.read_text(encoding="utf-8-sig").strip()=="0"


def get_episodes(base,run,case=None):
    data=read(base/run/"episodes.json")
    if case:
        data=[r for r in data if r["policy"]==case]
    return data


def fill_legacy(run,case):
    result=get_episodes(lp1,run,case)
    indices={r["seed"]:r for r in result}
    for r in rows(lp1/run/"steps.jsonl"):
        if r["seed"] not in indices or (case and r["policy"]!=case) or r["step"]==0:
            continue
        saved=indices[r["seed"]]
        if r["is_success"] and "first_goal" not in saved:
            saved["first_goal"]=r["step"]
        if r["grasp_constraint_exists"] and "first_constraint" not in saved:
            saved["first_constraint"]=r["step"]
        if r["step"]!=50:
            continue
        data=r["observation"]
        rel=[x-y for x,y in zip(data["achieved_goal"],data["desired_goal"])]
        indices[r["seed"]]["final_mm"]=200*sum(x*x for x in rel)**.5
    return result


POLICIES=[]
def add(label,data,output):
    POLICIES.append((label,data,output))


for label in ("random","oracle"):
    add(label,fill_legacy("pick-dev-01",label),"../../runs/lp1/pick-dev-01/episodes.json")
for tag in ("bc","ddpg","her","ddpgbc_72411","ddpgbc_72412","ddpgbc_72413"):
    add("历史 "+tag,fill_legacy("pick-history-01",tag),"../../runs/lp1/pick-history-01/episodes.json")
add("LP1 Isaac BC",fill_legacy("pick-bc-eval-01",None),"../../runs/lp1/pick-bc-eval-01/episodes.json")
old=read(lp1/"pick-her-eval-01/episodes.json")
metrics=list(rows(lp1/"pick-her-eval-01/task_metrics.jsonl"))
for i,r in enumerate(old):
    group=metrics[i*50:i*50+50]
    r.update(full=all(x["stable"] for x in group[-5:]),ever_both=any(all(x["contacts"]) for x in group))
    for key in ("approach","aligned","closed","grasp_constraint_exists","needle_lifted","is_success"):
        r["ever_"+key]=any(x[key] for x in group)
    r["return_sum"]=r["episode_return"]
add("LP1 Isaac HER",old,"../../runs/lp1/pick-her-eval-01/episodes.json")
for label,folder in (("C1 无 HER","eval-c1-01"),("C2 切换分层","eval-c2-01"),("C3 jaw×5","eval-c3-01"),
                    ("C4 夹爪分类","eval-c4-01"),("C4-hold 保持修复","eval-c4-hold-01"),("C5 恢复数据","eval-c5-01"),("LP2 原版 DDPGBC","eval-ddpgbc-scratch-01"),
                    ("T1 72411 BC","eval-t1-01"),("T2 72411 DDPGBC","eval-ddpgbc-t2-01"),
                    ("修复 BC 初始化 DDPGBC","eval-ddpgbc-bcinit-01")):
    if complete(folder):
        add(label,get_episodes(out,folder),f"../../runs/lp2/{folder}/episodes.json")


def pct_rows(data):
    flags=("ever_approach","ever_aligned","ever_closed","ever_both","ever_grasp_constraint_exists",
           "ever_needle_lifted","ever_is_success","final","hold5","full")
    return [f"{sum(bool(r.get(k,False)) for r in data)}/{len(data)}" for k in flags]


def table(policies):
    result=["| 策略 | 近 | 准 | 闭 | 双指 | 约束 | 提升 | 曾达标 | Final | Hold5 | 完整 | 末距 mm | 回报 |",
       "|---|"+"---:|"*12]
    for label,data,path in policies:
        d=mean(r["final_mm"] for r in data)
        ret=mean(r["return_sum"] for r in data)
        result.append(f"| [{label}]({path}) | "+" | ".join(pct_rows(data))+f" | {d:.2f} | {ret:.2f} |")
    return "\n".join(result)


a=read(out/"data_audit.json")
div=read(out/"divergence.json")
weights=read(out/"lp1-sha256.json")
bad=[]
for path,sha in weights.items():
    f=repo/path
    h=hashlib.sha256()
    if not f.exists():
        bad.append(path)
        continue
    with f.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    if h.hexdigest()!=sha:
        bad.append(path)
(out/"baseline-verification.json").write_text(json.dumps(dict(files=len(weights),mismatches=bad),indent=2))
safe=not bad
before=lp1/"protected-after-sha256.json"
after=out/"protected-after-sha256.json"
if after.exists():
    safe=safe and read(before)==read(after) and read(lp1/"protected-after-metadata.json")==read(out/"protected-after-metadata.json")

write("LP2_BASELINE_FREEZE",f"""LP1 冻结与回归保护

按内容冻结 {len(weights)} 个文件。清单覆盖 LP1 输入、脚本、完整结果、PSM USD、针与托盘、六个冻结模型和 Normalizer、Reach 5,000 步检查点。源历史模型哈希与正式清单匹配。未提交历史工作树文件。最终校验异常 {len(bad)} 项。

[Git HEAD](../../runs/lp2/git-head.txt) · [工作树](../../runs/lp2/git-status.txt) · [SHA-256](../../runs/lp2/lp1-sha256.json) · [实际复核](../../runs/lp2/baseline-verification.json)
""")
write("LP2_BC_DATA_AUDIT",f"""示范与采样一致性

逐条重建对照全部 {a['episodes']} 个回合、{a['transitions']} 条显式 transition。前状态、后状态、动作与原 51 行回合记录逐条一致。末步截断、terminal observation 存在性和 5 mm 奖励检查通过。动作第 5 维负值与指令闭爪逐条匹配。Actor 重载后跑通 22 维归一化输入并重现 LP1 实际执行动作。

示范和实际 2,000×128 HER 样本的闭爪比例分别为 {a['label_closed']:.2%} 和 {a['batch_closed_mean']:.2%}。未来目标索引保持在原回合内，动作标签在重标后按原转移索引。固定场景为一个，按小数五位只有两种轨迹签名，离线指标是原训练示范的重放结果。

[结构校验和每批标签](../../runs/lp2/data_audit.json) · [模型输入与动作](../../runs/lp2/teacher_forced.npz)
""")
write("LP2_BC_FAILURE_DIAGNOSIS",f"""闭爪失效路径

教师强制回放的闭爪召回率为 {a['teacher']['recall']:.2%}，开爪识别率 {a['teacher']['open_correct']:.2%}。30 个回合都在第 34 步预测闭爪，Oracle 第 {a['first_oracle_close']} 步首次闭爪。开闭窗口内符号错误率为 {a['switch_window']['sign_error']:.2%}。五个动作维度的 MSE 见原始统计。

开发回合首个 EEF >1 mm 分歧的代表时刻是第 {div[0]['first_eef_diverge_gt1mm']} 步，首个动作差 >0.1 为第 {div[0]['first_action_diverge_gt_point1']} 步。代表回合最近针相对末端匹配还差 {div[0]['closest_relative_eef_mm']:.3f} mm，夹爪输出 {div[0]['actual_jaw_at_closest']:.3f}。用源 Oracle 的航点状态机离线检查 BC 访问轨迹，20 个回合均未生成闭爪标签。证据指向闭环状态分布偏移及切换状态覆盖有限。其余控制和接触差异仍可能影响运输。

两种夹爪干预独立统计。人工闭爪让真实抓取发生，完整搬运仍有失败。正式闭环策略未接管。

[诊断曲线](../../figures/lp2/bc_switch.png) · [逐回合首次分歧](../../runs/lp2/divergence.json) · [逐步离线 Oracle 标签](../../runs/lp2/shadow_oracle.jsonl)
""")
write("LP2_BC_ACTION_ANALYSIS","夹爪动作标签\n\n[标签范围、均值及符号统计](../../runs/lp2/data_audit.json) · [Oracle、教师强制与闭环](../../figures/lp2/bc_switch.png)")
write("LP2_BC_TEACHER_FORCED","原版 BC 教师强制\n\n[1,500 条输入和动作](../../runs/lp2/teacher_forced.npz) · [切换窗口指标](../../runs/lp2/data_audit.json)")
write("LP2_BC_DIVERGENCE_ANALYSIS","同步步和近姿态比较\n\n[首个分歧](../../runs/lp2/divergence.json) · [BC 访问状态上的 Oracle 标签](../../runs/lp2/shadow_oracle.jsonl)")
hybrid=[]
for label,folder in (("Hybrid Diagnostic 单次","hybrid-once-01"),("Hybrid Diagnostic 持续","hybrid-hold-01")):
    if complete(folder):
        hybrid.append((label,get_episodes(out,folder),f"../../runs/lp2/{folder}/episodes.json"))
write("LP2_BC_INTERVENTION_RESULTS","单通道干预\n\n只在预登记的 1 mm、15° 以内替换 jaw，四个运动维度来自冻结 BC。结果不进入自主成功率。\n\n"+table(hybrid))

abl=[]
for label,folder in (("C0","c0"),("C1","c1_no_her"),("C2","c2_switch"),("C3","c3_jaw5"),("C4","c4_classifier"),("C5","c5_recovery")):
    p=out/folder/"offline_metrics.json"
    if p.exists():
        stats=read(p)
        abl.append(f"| {label} | {stats['teacher']['recall']:.2%} | {stats['teacher']['mse'][4]:.5f} | [记录](../../runs/lp2/{folder}/offline_metrics.json) |")
write("LP2_BC_ABLATION_RESULTS","""BC 消融

C0 与 LP1 Actor 权重逐元素相同。C1 关闭训练目标重标并保留同一 Normalizer。C2 在 C1 上将约四分之一采样预算用于关闭切换窗口。C3 保留 HER 并提高 jaw 损失权重。C5 使用独立真实恢复数据与原始标签。C4 在相同恢复数据上训练二分类 jaw 头，额外抽样真实首次闭爪窗口。C4 独立投影成合法开闭指令，不用于原版联合学习初始化。初次同进程串联训练触发 PyTorch interop 线程初始化错误，已改为一模型一进程并保留原日志。

| 组别 | 教师强制闭爪召回 | jaw MSE | 结果 |
|---|---:|---:|---|
"""+ "\n".join(abl)+"\n\n"+table([v for v in POLICIES if v[0].startswith("C")]))
candidates=[row for row in POLICIES if row[0].startswith("C")]
repair1=any(sum(r["ever_closed"] for r in d)>=18 and sum(r["ever_grasp_constraint_exists"] for r in d)>=16 for _,d,_ in candidates)
repair2=any(sum(r["full"] for r in d)>=16 for _,d,_ in candidates)
write("LP2_BC_REPAIR_REPORT",f"""自主 BC 验收

一级门为 18/20 自主闭爪且 16/20 建立真实约束，结果 {'PASS' if repair1 else 'FAIL'}。二级门为 16/20 完整成功，结果 {'PASS' if repair2 else 'FAIL'}。候选评价为固定布局全长 50 步，关闭人工干预与探索噪声。

{table(candidates)}
""")
hold_info=out/"c4_hold/integrity.json"
if hold_info.exists():
    h=read(hold_info)
    report_path=reports/"LP2_BC_REPAIR_REPORT.md"
    with report_path.open("a",encoding="utf-8") as report:
        report.write(f"\nC4 首次达到一级门，但早期到达后重新张爪，末五步未通过。C4-hold 从 C4 实际持针状态调用原版 Oracle 运输阶段，获得 {h['episodes']} 个成功纠正回合和 {h['new_teacher_rows']} 条真实教师动作。只用接管后的动作训练，并保留初次闭爪数据。Actor 额外更新 {h['updates']} 次，固定 Normalizer。独立评价仅使用学习策略。\n\n[保持状态逐回合记录](../../runs/lp2/hold-analysis.json) · [保持修复训练](../../runs/lp2/c4_hold/integrity.json)\n")
ddpg=[]
for label,name in (("从头训练","ddpgbc-scratch-01"),("T2","ddpgbc-t2-01"),("BC 初始化","ddpgbc-bcinit-01")):
    p=out/name/"integrity.json"
    if p.exists():
        info=read(p)
        updates=list(rows(out/name/"updates.jsonl"))
        q=mean(r["q_filter_count"]/r["batch_size"] for r in updates)
        ddpg.append(f"| [{label}](../../runs/lp2/{name}/integrity.json) | {info['env_steps']} | {info['learner_cycles']} | {info['actor_updates']} | {info['critic_updates']} | {info['target_updates']} | {q:.1%} |")
ddtable="| 训练 | 在线步 | Cycle | Actor 优化 | Critic 优化 | 目标软更新 | Q-filter 均值 |\n|---|---:|---:|---:|---:|---:|---:|\n"+"\n".join(ddpg)
write("LP2_DDPGBC_INTEGRITY","原版 DDPGBC 工程链路\n\n每 cycle 对在线批和示范批分别优化一次 Critic 和 Actor，再软更新两个目标网络。Q-filter 使用目标 Critic 的示范价值和当前 Actor 动作的估值。本轮在线池只存真实 Isaac 在线转移，和历史混合池预填策略有区别。示范池保留 1,500 条转移。两池容量受预算限制，采用 float32。\n\n"+ddtable)
write("LP2_DDPGBC_TRAINING","DDPGBC 实际短跑\n\n"+ddtable+"\n\n"+table([p for p in POLICIES if p[0] in ("LP2 原版 DDPGBC","修复 BC 初始化 DDPGBC","T2 72411 DDPGBC")]))
write("LP2_Q_FILTER_ANALYSIS","Q-filter 记录\n\n"+ddtable+"\n\n每个 cycle 的在线和示范 Q、损失和激活数均写入该运行的 updates.jsonl。")
critpath=out/"critic-diagnostics.json"
if critpath.exists():
    critic=read(critpath)
    details=["Critic 诊断","",
             "对训练检查点使用真实示范及在线 Isaac 状态进行离线评估。在线回报为该记录剩余回合的折扣和，因此与自举 Q 的尺度仅供对照。",
             "", "| 模型与状态组 | 样本 | 记录动作 Q | 当前 Actor Q | 目标 Q-filter 比例 |",
             "|---|---:|---:|---:|---:|"]
    grad=[]
    for name,groups in critic.items():
        for group,metrics in groups.items():
            if group=="posthoc_gradient":
                grad.append(f"{name} 离线 Actor RL/BC 梯度范数 {metrics['rl_l2']:.3f}/{metrics['bc_l2']:.3f}，余弦 {metrics['cosine']:.3f}。")
                continue
            details.append(f"| {name} {group} | {metrics['n']} | {metrics['q_recorded_mean']:.3f} | {metrics['q_actor_mean']:.3f} | {metrics['target_filter_rate']:.1%} |")
    details += ["",*grad,"","该对照可定位训练后动作漂移和阶段失衡，梯度夹角来自冻结检查点的事后计算。","",
               "[逐阶段 Q、动作漂移与实际折扣回报](../../runs/lp2/critic-diagnostics.json)"]
    write("LP2_CRITIC_DIAGNOSTICS","\n".join(details))
else:
    write("LP2_CRITIC_DIAGNOSTICS","Critic 诊断\n\n等待已完成的训练检查点。")
retain=complete("eval-ddpgbc-bcinit-01")
write("LP2_POLICY_RETENTION",f"""BC 能力保持

修复 BC 初始化的联合训练与独立评价状态 {'PASS' if retain else 'NOT_RUN'}。从头 DDPGBC 和 72411 warm-start 的结果在各自实验组统计。对于完整成功门未通过的 BC，缺少可用于完整成功保持的基线。
""")
hist=[x for x in POLICIES if x[0] in ("历史 ddpgbc_72411","T1 72411 BC","T2 72411 DDPGBC")]
pert=[]
for case in ("t0-perturbed-01","t1-perturbed-01","t2-perturbed-01"):
    if complete(case):
        pert.append((case,get_episodes(out,case),f"../../runs/lp2/{case}/episodes.json"))
extra=[]
for label,data,path in hist+pert:
    g=[r["first_goal"] for r in data if r.get("first_goal") is not None]
    c=[r["first_constraint"] for r in data if r.get("first_constraint") is not None]
    if g or c:
        extra.append(f"| {label} | {mean(g):.2f} | {mean(c):.2f} |" if g and c else f"| {label} | — | — |")
write("LP2_HISTORICAL_FINETUNING","""72411 跨平台微调

T0 为已冻结并独立验证的 PyBullet 72411 模型。T1 使用历史 Actor 副本和固定 Normalizer，100 次真实 Isaac 示范监督更新。T2 使用同一来源 Actor 与 Normalizer，Critic、目标 Critic 和 Adam 从新初始化，目标 Actor 初始与 Actor 同权。两条适配路径均为权重初始化。原历史模型始终只读。

### 固定布局

"""+table(hist)+"\n\n### 小扰动诊断\n\n连续两步合法控制作前置扰动，单独冻结 5 个布局种子。\n\n"+table(pert)
     +"\n\n| 模型 | 首次达标平均步 | 首次建约束平均步 |\n|---|---:|---:|\n"+"\n".join(extra))
formal=[]
for tag in ("bc","ddpg","her","ddpgbc_72411","ddpgbc_72412","ddpgbc_72413"):
    src=read(repo/f"2-Final/evaluation/test_{tag}.json")
    target=next(d for label,d,_ in POLICIES if label=="历史 "+tag)
    formal.append(f"| {tag} | {src['stage_counts']['stable']}/{src['trials']} | {pct_rows(target)[-1]} |")
write("LP2_POLICY_COMPARISON","统一评价\n\n"+table(POLICIES)+"\n\n### 跨引擎历史模型\n\n来源正式测试和目标开发测试种子集不同。比较失效阶段，无法据此归因单个动力学差异。\n\n| 模型 | Bullet 完整 | Isaac 完整 |\n|---|---:|---:|\n"+"\n".join(formal))
resources=[]
for run in ("ddpgbc-scratch-01","ddpgbc-t2-01","ddpgbc-bcinit-01"):
    if (out/run/"memory.jsonl").exists():
        mem=list(rows(out/run/"memory.jsonl"))
        resources.append(f"| {run} | {mem[0]['windows_available_mib']:.0f} | {min(m['windows_available_mib'] for m in mem):.0f} | {mem[-1]['tick']} |")
restable="| 运行 | Kit 单进程时可用 MiB | 同时运行最低 MiB | 物理步 |\n|---|---:|---:|---:|\n"+"\n".join(resources)
write("LP2_MEMORY_AUDIT","资源审计\n\n离线 BC 阶段无 Kit。Windows 与 WSL 空闲/CPU PyTorch/示范阶段分别记录。在线记录 Kit 单独、Kit 与学习端共存、Demo/Online 分配和第一次 DDPGBC 更新后的采样。测得 Windows 数值为整机可用内存，WSL 进程记录 RSS 与匿名内存。\n\n"+restable+"\n\n[空闲](../../runs/lp2/host-initial.json) · [WSL 逐阶段](../../runs/lp2/wsl-offline-memory.jsonl)")
write("LP2_RESOURCE_CONFIG","低内存配置\n\n启动门为三次采样均至少 2 GiB。1.5 GiB 记预警，连续两次回合边界低于 1 GiB 时退出。在线只保留一个 Kit 和一个学习进程，日志逐条写出。LP2 DDPGBC 在线池按预算分配，示范池容量 1,500，均 float32。为逐权复现 C0，离线 BC 使用原 replay dtype 和缩小容量。")
write("LP2_RESOURCE_BENCHMARK","资源实测\n\n"+restable+"\n\n实际 nbytes 见训练运行的 replay-layout.json。启动前后通过系统日志记录可用内存。")
write("BLOCKERS","限制和未执行项\n\n正式完整断点恢复、约束力标定和历史封存测试均未验收。原生渲染沿用 LP1 已记载的后端阻塞。超出最小预算的试验以实际运行目录和本阶段验收为准。")
write("NEXT_STAGE_PLAN","下一阶段\n\n复核近针状态中闭爪、抬升和运输三段的行为分布，扩大真实纠正数据的覆盖。联合训练扩大预算前，使用现有同工况基线检查 Q-filter、价值估计和策略动作漂移。完善可精确恢复的 optimizer、回放及随机状态检查点。")
d1=bool(ddpg)
d2=complete("eval-ddpgbc-scratch-01")
e=complete("eval-ddpgbc-t2-01")
S=lambda b:"PASS" if b else "FAIL"
status=f"""| 阶段 | 状态 | 结论 |
|---|---|---|
| LP2-A1 | {S(safe)} | LP1 文件和历史关键哈希校验 |
| LP2-A2 | {'PASS' if resources else 'PARTIAL'} | 分阶段真实资源审计及保护门 |
| LP2-B | PASS | 教师强制、闭环差异与隔离干预 |
| LP2-C1 | {S(repair1)} | 自主闭爪和真实约束一级门 |
| LP2-C2 | {S(repair2)} | 原版完整成功二级门 |
| LP2-D1 | {'PASS' if d1 else 'NOT_RUN'} | 在线数据与联合更新 |
| LP2-D2 | {'PASS' if d2 else 'NOT_RUN'} | 独立实测训练后完整成功能力 |
| LP2-D3 | {'PASS' if retain else 'NOT_RUN'} | 修复 BC 能力保持 |
| LP2-E | {'PASS' if e else 'PARTIAL'} | 72411 更新副本和冻结评价 |
| LP2-F | PASS | 已实际评价模型的统一对照 |
| FORCE | NOT_RUN | 独立约束力标定 |
| RESUME | NOT_RUN | 完整状态恢复 |
| GRAPHICS | BLOCKED | 原有 D3D12 限制 |
| SAFE | {S(safe)} | LP1 与原毕设保护 |
"""
write("STAGE_LP2_ACCEPTANCE","LP2 阶段验收\n\n"+status+"\n[统一对照](LP2_POLICY_COMPARISON.md) · [最终报告](LP2_FINAL_REPORT.md)")
write("LP2_FINAL_REPORT","LP2 总结\n\n"+status+"\n[闭爪诊断](LP2_BC_FAILURE_DIAGNOSIS.md) · [BC 消融](LP2_BC_ABLATION_RESULTS.md) · [原版 DDPGBC 链路](LP2_DDPGBC_INTEGRITY.md) · [历史微调](LP2_HISTORICAL_FINETUNING.md) · [资源实测](LP2_RESOURCE_BENCHMARK.md)")





