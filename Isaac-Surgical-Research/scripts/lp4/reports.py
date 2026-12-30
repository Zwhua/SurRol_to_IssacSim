"""Build LP4 deliverables only from frozen artifacts and measured runs."""
import csv
from pathlib import Path
import statistics

from analyze import OUT, REPORT, ROOT, raw, read

def md(name,title,*paragraphs):
    (REPORT/(name+".md")).write_text("# "+title+"\n\n"+"\n\n".join(paragraphs)+"\n",encoding="utf-8")

def link(path,label):
    return f"[{label}](../../{path})" if (ROOT/path).exists() else label+"（未生成）"

def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+
                     ["| "+" | ".join(str(x) for x in row)+" |" for row in rows])

def fmt(v):
    return "—" if v is None else f"{v:.3f}"

def policy_table(groups):
    keys=("approach","aligned","jaw_closed","same_object_contact","ever_grasp","ever_lift","is_success","final","hold5","full")
    return table(("策略","回合","接近","对准","闭爪","双指","约束","抬升","曾达标","Final","Hold5","完整","中位末距 mm","平均回报"),
                 [(name,g["n"],*(g[k] for k in keys),fmt(g["median_mm"]),fmt(g["mean_return"])) for name,g in groups.items()])

def run():
    gate=read(REPORT/"LP4_ORACLE_GATE.json",{"status":"BLOCKED","release":False,"checks":{},"counts":{},"grasp_events":{}})
    layouts=read(REPORT/"LP4_LAYOUT_MANIFEST.json",[])
    result=read(OUT/"comparison.json",{})
    archive=read(OUT/"historical-models.json",{})
    inference=read(OUT/"historical-numerics.json",read(OUT/"historical-numerics-archive.json",{}))
    protected=read(OUT/"protection.json",{})
    source=read(OUT/"source-replay.json",[])
    supplemental=read(OUT/"extended-evidence.json",{})
    her=read(OUT/"her-contract.json",{})
    training=read(OUT/"rl/integrity.json",{})
    rl_trace=raw(OUT/"rl/steps.jsonl")
    rl_partial=[r for r in rl_trace if r["step"]>0]
    rl_updates=raw(OUT/"rl/learner-updates.jsonl")
    bc_result=result.get("bc-evaluation",{})
    bc_gate_wait=any(r.get("stage")=="train_bc.py" for r in raw(OUT/"offline-gates.jsonl"))
    demonstrations=result.get("demonstrations",{}).get("demo",{})
    demo_stats=read(OUT/"demo-diversity.json",{})
    compare={}
    for label in ("development","policies","bc-evaluation","rl-evaluation","correction-evaluation"):
        compare.update(result.get(label,{}))
    fixed=read(OUT/"fixed-regression/episodes.json",[])
    dev_oracle=gate["counts"].get("oracle",{})
    dev_random=gate["counts"].get("random",{})
    lifecycle=raw(OUT/"mechanism/grasp-events.jsonl")
    exercise=sum(e.get("reason")=="open" for e in lifecycle)
    loss_events=raw(OUT/"mechanism-loss/grasp-events.jsonl")
    loss_exercise=sum(e.get("reason")=="lost_bilateral" for e in loss_events)
    source_success=sum(r["outcome"]["stages"]["stable"] for r in source)
    baseline_hashes=read(OUT/"baseline-sha256.json",{})
    safe=bool(protected) and not protected["mismatches"] and not any(protected["historical_changes"].values())
    md("LP4_BASELINE_FREEZE","LP4 历史保护与回归复验",
       f"SHA-256 清单含 {len(baseline_hashes)} 个源文件及既有工件。保留 Reach 5000 步模型、固定版 Oracle、72411、T1、C4-hold、LP3 Critic 和 T2。LP3 的 BLOCKED 与 P2–P4 未运行状态保持独立。",
       (f"固定版 T0 在 LP4 环境的独立回归复验完整成功 {sum(r['full'] for r in fixed)}/{len(fixed)}。"
        if fixed else "独立固定版 T0 回归复验未完成。"),
       "、".join([link("runs/lp4/baseline-sha256.json","冻结清单"),link("runs/lp4/protection.json","最终保护核验")]))
    md("LP4_SOURCE_TASK_AUDIT","LP4 原任务、物理和评价源码审计",
       "3B 的本地注册入口将 NeedlePickOrg3B-v0 映射到 surrol.tasks.needle_pick_org:NeedlePick，50 步 TimeLimit。继承 PsmEnv 和 SurRoL 默认 0.2 s 控制周期。固定版走 needle_pick_RL_2，采用不同的 yaw 和接触生命周期。",
       "Org3B 源文件的 WORKSPACE_LIMITS 注释范围与实际运行控制不同。PsmEnv 读取 WORKSPACE_LIMITS1，额外加 10.2 mm EEF/TIP 偏置。针原点随机采样依次读取 yaw、x、y 三个 np.random.rand，60 个物理子步沉降后取两个 np.random.randn 生成目标 XY。源码没有无效布局的拒绝采样。Goal 的 XY 高斯分布未经裁剪。",
       "源开发 Oracle 30/30，Random 0/30。源 3D 封存 Oracle 100/100、DDPGBC 30k 50/100，封存布局只用作历史背景。迁移前登记 27/30 Oracle 门，相同源开发布局上要求 Random 完整成功为零。",
       "、".join([link("TASK_EQUIVALENCE_PROTOCOL.md","I0 契约"),link("SURROL_MODULE_AUDIT.md","I0 模块审计"),
         link("MIGRATION_MAPPING.csv","I0 映射"),link("reports/lp4/LP4_FIXED_ORG_DIFFERENCES.csv","固定版与 Org3B 差异")]))
    differences=[
      ("针初始位置和 yaw","LP1 固定 [0.55,0,0.6872] / 18°","源根位姿 XY 各均匀 ±10 mm，Z 0.6872 m，yaw 均匀 ±90°","使用原 MT19937 顺序与显式根位姿，之后真实沉降"),
      ("机器人与托盘","PSM 同姿态，托盘 [0.55,0,0.6751] m","PSM1 基座 [0.05,0.24,0.8524] m yaw −110°，EEF 起点 [0.50,0.05,0.7202] m","复用原资产、PSM 伺服，记录实际 q/EEF/TIP/RCM"),
      ("可用工作区","相同有效范围，裁剪保留原边界余量","[0.50,0.60]、[−0.05,0.05]、[0.6852,0.7552] m，裁剪余量 XY 4 mm，上方 16 mm","控制器使用 SI"),
      ("目标","固定 [0.55,0,0.7152] m","XY 高斯 σ=10 mm，Z 0.7152 m","目标保持源分布"),
      ("动作","XYZ 10 mm，yaw 30°，夹爪以符号控制","XYZ 10 mm，yaw 20°，同符号规则，张开总角 40°","独立 action 契约"),
      ("约束激活","闭爪时先查双指同针","闭爪时也查双指同一刚体","按 PhysX 身份筛选真实针"),
      ("建立约束","激活后 marker 首次抬升 >5 mm","激活后控制步末再次看到双指同针，haptic=True 跳过高度门","使用 Org 独立状态机"),
      ("约束维持","至少一指接触可维持","必须双指接触同一刚体，张爪或失去双指接触时释放","可见事件和独立 fixed joint"),
      ("位置成功","严格小于 5 mm","严格小于 5 mm","距离只决定原生奖励 −1/0"),
      ("完整成功","原位置成功和末五步持续抓取","继承末五步逐步达标、有约束、闭爪且有接触，并要求历史真实抓取和抬升 >5 mm","保存位置和完整成功"),
      ("时限","50 步截断","50 步截断，0.2 s/步","CPU PhysX 240 Hz、48 子步，终止观测留存")
    ]
    with (REPORT/"LP4_FIXED_ORG_DIFFERENCES.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(("项目","固定版","Org3B","Isaac 落地"))
        writer.writerows(differences)
    actual=[r for r in layouts if r.get("isaac_reset")]
    evaluated=[r for r in layouts if r.get("validity")=="PASS"]
    replay_errors=[r["oracle_repeat_error"] for r in layouts if r["oracle_repeat_error"]]
    marker=[r["isaac_marker_error_vs_source_m"]*1000 for r in actual]
    md("LP4_LAYOUT_GENERATION","LP4 原布局重建",
       f"用旧源评估的 30 个开发 seed 重建显式物理布局。目标逐项与冻结的 3B 开发归档相符。已记录 {len(actual)} 个实际 Isaac reset 和 {len(evaluated)} 个通过有效性检查的不同布局。",
       "原任务连续分布。报告用 yaw 小于 −30°、介于两者、超过 +30° 三桶描述覆盖。分类只用于汇总。原封存布局未参与调参。Actor 兼容层仅将位置乘 5，姿态/角度保留原单位。",
       "、".join([link("runs/lp4/source-layouts.json","30 个源计划布局"),link("reports/lp4/LP4_LAYOUT_MANIFEST.json","实际 reset 及源观测"),
          link("figures/lp4/layouts.png","米制位置和姿态分布")]))
    md("LP4_RESET_VALIDATION","LP4 显式布局恢复",
       f"有效性检查包括有限关节状态、初始 EEF 误差、托盘接触、针速度和 reset 无旧约束。重复恢复已记录 {len(replay_errors)} 个布局。最大重复 marker 差 {fmt(1000*max(e['marker_m'] for e in replay_errors) if replay_errors else None)} mm。初始 Isaac 对 Bullet marker 的中位绝对位置差 {fmt(statistics.median(marker) if marker else None)} mm。",
       f"Bullet 匹配布局复验为 {source_success}/{len(source)} 完整成功。" if source else "Bullet 匹配复验未完成，源平台的归档观测和阶段成绩仍可核对。",
       link("reports/lp4/LP4_LAYOUT_MANIFEST.json","逐布局几何、关节及恢复误差"))
    joint=gate.get("grasp_events",{})
    md("LP4_ORG_GRASP_STATE_MACHINE","LP4 Org3B 独立抓取状态机",
       "闭爪命令前查上一子步双指接触同一根针，控制步后若激活且仍有双指即创建 PhysX FixedJoint。无需预先抬升。持续约束每控制步查双指，若有一指脱离即删除约束并清除激活。张爪及 reset 清理约束。",
       f"开发实验观察到 {joint.get('authored',0)} 次实际约束创建，覆盖 {joint.get('layouts',0)} 个布局。诊断试验实际张爪释放 {exercise} 次。隔离的真实单指失触释放 {loss_exercise} 次。联合使用真实针刚体接触路径和真关节，USD 无限断裂力与 Bullet maxForce=20 仍未标定等效。",
       link("runs/lp4/development/grasp-events.jsonl","约束原始事件"))
    md("LP4_ORG_CONTACT_VALIDATION","LP4 真实接触、抬升和释放",
       f"开发时约束创建不符合针刚体双指接触的记录数为 {joint.get('unsafe_authors',0)}。事件表各自保留 open、lost_bilateral 和 reset 的计数。隔离诊断使用既有 Oracle 遍历布局，建立约束后张爪。",
       (f"检验到 {len(supplemental.get('physical_wrong_body_negatives',[]))} 个双指同一非针物体的真实负样本，均未建立针抓取约束。" if supplemental.get("physical_wrong_body_negatives") else "本批实际日志未见双指同时接触同一非针物体的负例。刚体身份过滤由日志和源码核对。"),
       "闭爪状态下的单指失触诊断只驱动一个实际夹爪关节。原版 Oracle 与策略实验维持独立的双指控制。生产任务不注入假接触。接触采用真实 PhysX 报告及正冲量。动作过程中不写针变换。相同接触摩擦、求解和刚体细节并未由两个引擎定标一致。",
       "、".join([link("runs/lp4/development/grasp-events.jsonl","实际事件和针身份"),link("runs/lp4/mechanism-loss/grasp-events.jsonl","真实单指失触诊断")]))
    md("LP4_TASK_EQUIVALENCE","LP4 任务契约与 HER",
       "19 维观测由 EEF 位姿及夹爪、针 COM、相对位置、marker 和 marker 欧拉角组成。Obs 19 + 目标 3 用于 Actor。原始作用量为 XYZ、yaw、夹爪符号五维。距离严格小于 5 mm 时奖励 0，否则 −1。50 步截断，提供 terminal observation。",
       (f"源 HER future 采样在 {her['episodes']} 条真实轨迹中核验了 {her['batch_size']} 项，"
        f"{her['relabeled']} 项被重标。每个 future 均在本回合，奖励按新目标重算。" if her else "源 HER 重标验证尚未完成。"),
       link("runs/lp4/her-contract.json","实际 HER 审计及重算样本"))
    md("LP4_ORACLE_RESULTS","LP4 原 Oracle 与 Random 对照",
       f"预登记 Oracle 门为 27/30，当前工程状态 **{gate['status']}**。源 Oracle 使用针 marker 航点、yaw 折返、原推进阈值和原动作幅度。",
       policy_table(gate["counts"]),
       "、".join([link("reports/lp4/LP4_ORACLE_GATE.json","机读门控"),link("runs/lp4/development/steps.jsonl","逐步原生状态")]))
    md("LP4_LAYOUT_FAILURE_ANALYSIS","LP4 按布局与阶段的失败",
       table(("策略","yaw 类别","回合","完整","首个缺失阶段计数"),
             [(k,c,v["n"],v["full"],", ".join(f"{s}={n}" for s,n in v["failures"].items()) or "—")
              for k,g in compare.items() for c,v in g["categories"].items()]),
       "720012 在闭爪开始时检测到双指并激活。控制步末未保留双指同针，未创建约束。初始接近和对准均通过。其他失败按各布局原始事件核对。",
       "首个缺失阶段用于定位现象。不同控制器、接触与约束参数共同影响结果。",
       "、".join([link("runs/lp4/comparison.json","类别和失败计数"),link("runs/lp4/extended-evidence.json","单布局原始状态对照")]))
    md("LP4_HISTORICAL_POLICY_TRANSFER","LP4 历史模型与数值迁移",
       f"真实 Org3B 模型来自 3B/3C 的 DDPGBC 训练。BC、DDPG 和 DDPG/HER 的冻结 Org3B 模型未定位，见历史清单。正式历史比较使用 3D 冻结的 trained 30k。",
       table(("模型","冻结来源","最大动作误差","状态"),
             [(k,v["path"],f"{inference[k]['max_action_abs_error']:.2e}" if k in inference else "—",
               "PASS" if k in inference else "NOT_RUN") for k,v in archive.get("frozen",{}).items()]),
       link("runs/lp4/historical-models.json","权重、校验和与历史成绩来源"))
    hist={k:v for k,v in compare.items() if k.startswith("historical")}
    md("LP4_ZERO_SHOT_RESULTS","LP4 随机布局历史 Actor 零样本",
       ("在原生 Isaac 相同开发布局独立闭环，关闭更新和探索，无 Oracle 辅助。" if hist else "NOT_RUN。历史 Actor 原生闭环尚未完成。"),
       policy_table(hist),
       "3C 的同一冻结训练模型源开发 14/30，3D 封存 50/100。封存结果使用不同布局，仅作历史参照。",
       (f"相同开发布局上的源→Isaac 成败变化为 {supplemental.get('historical_matched_development',{}).get('paired_counts',{})}，其中 1 表示完整成功。初始沉降误差逐布局记录。" if hist else "未完成实际配对。"),
       link("runs/lp4/policies/episodes.jsonl","实际 Isaac 历史模型回合"))
    md("LP4_FIXED_TO_RANDOM_TRANSFER","LP4 固定版策略跨任务对照",
       "仅使用预登记的五布局子集。模型仍生成归一化动作，按 Org3B 的 20° yaw 解释。固定源任务的 30° 与随机任务构成明确差异。C4-hold 的夹爪映射来自其分类输出符号。",
       policy_table({k:v for k,v in compare.items() if k.startswith("fixed")}))
    md("LP4_DEMONSTRATION_REPORT","LP4 多布局真实示范",
       (f"实际尝试 {demonstrations['n']} 次，完整成功 {demonstrations['full']} 次，使用 {demonstrations['unique']} 个独立物理布局。"
        if demonstrations else "NOT_RUN。门控后的真实示范未产生完整回合。"),
       "收集使用独立的源分布 seed。保存完整原生 50 步、实际动作、接触、约束、终止观测和失败尝试。",
       link("runs/lp4/demonstrations/steps.jsonl","示范原日志"))
    md("LP4_DATA_DIVERSITY","LP4 布局、动作与达成轨迹多样性",
       (f"成功示范 {demo_stats['success']} 条，动作签名 {demo_stats['unique_actions']} 个，达成目标轨迹签名 {demo_stats['unique_achieved']} 个。" if demo_stats else "NOT_RUN。"),
       "按整个布局划分训练和验证。历史 30 开发布局只用于模型闭环评价，正式冻结的另一组布局未使用。",
       link("reports/lp4/LP4_DATA_SPLIT.json","整布局划分"))
    bc_logs={name:raw(OUT/f"bc/{name}.jsonl") for name in ("bc_continuous","bc_classifier")}
    bc_rows=[(k,r[-1]["step"],fmt(r[-1]["total"]),fmt(r[-1]["xyz"]),fmt(r[-1]["yaw"]),fmt(r[-1]["jaw"]),
              f'{r[-1]["close_recall"]:.1%}',f'{r[-1]["open_recall"]:.1%}') for k,r in bc_logs.items() if r]
    phase_diag=[]
    for name in ("oracle","historical_trained","bc_continuous","bc_classifier","bc_corrected"):
        vals=supplemental.get("phase_diagnostics",{}).get(name,[])
        timings=[v["first_close"] for v in vals if v["first_close"] is not None]
        if not vals:
            continue
        phase_diag.append((name,len(vals),fmt(statistics.median(timings) if timings else None),
            sum(v["first_alignment"] is not None for v in vals),sum(v["first_bilateral"] is not None for v in vals),
            sum(v["first_close"] is not None and (v["first_alignment"] is None or v["first_close"]<v["first_alignment"]) for v in vals)))
    md("LP4_BC_TRAINING","LP4 低资源行为克隆",
       "CPU 共享 Actor 初始化及历史网络形状。连续五维 MSE 与 XYZ/yaw 回归加二分类夹爪各预算 2,000 次 Adam 更新。正常训练使用不同布局的验证集。",
       table(("策略","更新","总损失","XYZ","yaw","jaw","闭爪召回","开爪召回"),bc_rows),policy_table(bc_result),
       table(("策略","回合","首次闭爪中位步","对准","双指","首次闭爪早于对准或未对准"),phase_diag),
       "仅统计实际完成的独立 Isaac 闭环，没有权重更新和接管。连续模型 jaw 为 MSE，分类夹爪 jaw 为 BCE。",
       "、".join([link("runs/lp4/bc/bc_continuous.pt","连续 BC 权重"),link("runs/lp4/bc/bc_classifier.pt","分类夹爪权重"),link("runs/lp4/bc-evaluation/episodes.jsonl","独立原生评价")]))
    md("LP4_BC_ABLATION","LP4 连续夹爪与分类夹爪消融",policy_table(bc_result))
    corrected=result.get("correction-evaluation",{})
    corrected_trials=result.get("correction",{}).get("correction_teacher",{})
    correction_plan=read(OUT/"correction-plan.json",{})
    correction_log=raw(OUT/"bc/correction.jsonl")
    teacher_steps=[r for r in raw(OUT/"correction/steps.jsonl") if r.get("teacher_action") is not None]
    md("LP4_BC_CORRECTION_RESULTS","LP4 真实纠正数据",
       "已实际采集并独立复验纠正后策略。" if corrected else "尚无完成的独立纠正策略闭环。",
       (f"受控采集 {corrected_trials['n']} 个实际布局，其中 {corrected_trials['full']} 个回合在教师参与后完整成功。受控回合只用于训练数据。" if corrected_trials else "纠正数据未采集。"),
       (f"基线 {correction_plan['base_policy']}。从 {len(teacher_steps)} 个实际状态取教师动作标签，{sum(r.get('teacher_control',False) for r in teacher_steps)} 步由教师实际执行。剩余标签对应 Actor 自身访问的状态。" if correction_plan else "无纠正方案执行证据。"),
       (f"完成 {correction_log[-1]['step']} 次纠正更新，使用原 BC Normalizer。混合不同真实布局的原示范与纠正数据。" if correction_log else "纠正更新未完成。"),
       policy_table(corrected),
       "、".join([link("runs/lp4/correction/steps.jsonl","教师动作与实际执行标记"),link("runs/lp4/bc/correction.pt","纠正权重"),link("runs/lp4/correction-evaluation/episodes.jsonl","无接管独立评价")]))
    md("LP4_RL_INTEGRITY","LP4 随机任务 DDPG/HER 链路",
       (f"原版 DDPG/HER 完成 {training['env_steps']} 步、{training['episodes']} 回合。Adam 实际更新 {training['optimizer_steps']}。"
        if training else f"PARTIAL。已记录 {len(rl_partial)} 个真实步。最后可见的更新计数为 {rl_updates[-1]['counters'] if rl_updates else {}}。" if rl_partial else "NOT_RUN。"),
       policy_table(result.get("rl-evaluation",{})),
       "工程链路与抓取能力分别评价。短跑未用于继续 LP3 P2–P4。",
       "、".join([link("runs/lp4/rl/integrity.json","真实更新计数"),link("runs/lp4/rl/step_001000.pt","1,000 步权重"),link("runs/lp4/rl-evaluation/episodes.jsonl","独立推理轨迹")]))
    md("LP4_POLICY_COMPARISON","LP4 实际运行策略总表",policy_table(compare),
       "分母 30 表示冻结的整组开发布局，分母 5 的固定迁移和链路抽查共享预登记五布局子集。")
    resource_rows=[]
    for path in sorted(OUT.iterdir()):
        samples=read(path/"memory-preflight.json",[]) if path.is_dir() else []
        trace=raw(path/"resources.jsonl") if path.is_dir() else []
        values=[q["free_mib"] for q in trace if "free_mib" in q]
        summary=read(path/"summary.json",{}) if path.is_dir() else {}
        if samples or values:
            resource_rows.append((path.name,", ".join(str(x//1024) for x in samples),fmt(min(values) if values else None),
                sum(bool(q.get("warning")) for q in trace),fmt(summary.get("elapsed_s")),fmt((summary.get("steps",summary.get("episodes",0)*50)/summary["elapsed_s"] if summary.get("elapsed_s") else None)),fmt(max(
                    (q.get("kit_working_set_mib",0) for q in trace),default=0) or None)))
    md("LP4_RESOURCE_BENCHMARK","LP4 资源和运行预算",
       "原生 renderer-free Isaac 5.1，CPU PhysX、单环境及串行 Kit。启动三次至少 2 GiB，低于 1.5 GiB 记警告，连续两个回合开头低于 1 GiB 安全退出。CPU learner 只在指定阶段串行启动。按真实计数报告墙钟与吞吐。",
       table(("阶段","启动 MiB","回合边界最小 MiB","警告","墙钟 s","控制步/s","Kit 峰值工作集 MiB"),resource_rows),
       "阶段目录保存 GPU 前后读数与退出状态。早期已完成的试验只有主机内存及 CPU 样本，列中无数值的指标未测得。",
       link("figures/lp4/resources.png","资源曲线"))
    if not (REPORT/"LP4_DATA_SPLIT.json").exists():
        from analyze import save
        save(REPORT/"LP4_DATA_SPLIT.json",dict(status="NOT_RUN",planned_demo_seeds=list(range(728900,728940)),
            development_seeds=list(range(720001,720031)),final_sealed="NOT_RUN"))
    completed=dev_oracle.get("n")==30 and dev_random.get("n")==30
    statuses=[
       ("LP4-A1","PASS" if safe else "PARTIAL","冻结哈希复核"),
       ("LP4-A2","PASS","源注册、布局、Oracle、成功契约与差异表"),
       ("LP4-B1","PASS" if len(evaluated)==30 else "PARTIAL","源布局和实际 reset"),
       ("LP4-B2","PASS" if gate["checks"].get("replay") else "PARTIAL","显式重复恢复"),
       ("LP4-C1","PASS" if gate["checks"].get("contacts") and exercise>=5 else "PARTIAL","双指同针、真关节、张爪与 reset"),
       ("LP4-C2","PASS" if her and completed else "PARTIAL","低维、时限、奖励与 HER"),
       ("LP4-D1","PASS" if dev_oracle.get("n")==30 else "PARTIAL","原生 Oracle 多布局"),
       ("LP4-D2",gate["status"],"预登记工程门"),
       ("LP4-E1","PASS" if inference else "NOT_RUN","源网络与独立数字推理"),
       ("LP4-E2","PASS" if hist and next(iter(hist.values()))["n"]==30 else "PARTIAL" if hist else "NOT_RUN","零样本 Isaac 闭环"),
       ("LP4-F1","PASS" if demonstrations.get("full",0)>=30 else "PARTIAL" if demonstrations else "NOT_RUN","真实示范和失败"),
       ("LP4-F2","PASS" if demo_stats else "NOT_RUN","独特布局与轨迹"),
       ("LP4-G1","PASS" if bc_result.get("bc_continuous",{}).get("n")==30 else "PARTIAL" if bc_rows else "BLOCKED" if bc_gate_wait else "NOT_RUN","连续 BC"),
       ("LP4-G2","PASS" if bc_result.get("bc_classifier",{}).get("n")==30 else "PARTIAL" if bc_rows else "BLOCKED" if bc_gate_wait else "NOT_RUN","分类夹爪"),
       ("LP4-G3","PASS" if corrected.get("bc_corrected",{}).get("n")==30 else "PARTIAL" if corrected or (OUT/"correction/summary.json").exists() else "NOT_RUN","失败触发的纠正"),
       ("LP4-H","PASS" if training and "ddpg_her" in compare else "PARTIAL" if training or rl_partial else "NOT_RUN","真实 DDPG/HER 后独立推理"),
       ("GRAPHICS","NOT_RUN","原生渲染保留独立支线"),
       ("SAFE","PASS" if safe else "PARTIAL","保护清单和毕业设计比对")
    ]
    md("STAGE_LP4_ACCEPTANCE","LP4 验收",table(("编号","状态","证据"),statuses),
       link("reports/lp4/LP4_FINAL_REPORT.md","结论和证据索引"))
    md("BLOCKERS","LP4 未通过或未运行项",
       table(("阶段","状态","受影响内容"),[r for r in statuses if r[1]!="PASS"]),
       "先检查资源启动采样、实际原生日志和机读 Oracle 门。未达到阶段条件的策略成绩不写入已验收结论。",
       link("reports/lp4/LP4_ORACLE_GATE.json","工程门"))
    md("NEXT_STAGE_PLAN","LP4 后续研究",
       "用失败状态补充实际闭爪与双指接触数据，按独立布局验证夹爪开闭切换。当前两组 BC 和纠正 BC 的完整成功均为 0/30。纠正结果只记录额外出现的抓取约束。",
       "校准抓取约束断裂力和控制跟踪，再比较闭爪后实际接触与运输的跨引擎差异。最终冻结布局只在模型和超参数冻结后用于独立评价。",
       "LP3 中 Critic 的原门控独立保留。")
    trained_hist=hist.get("historical_trained",{})
    fixed_transfer=[(k,v.get("full"),v.get("n")) for k,v in compare.items() if k.startswith("fixed_")]
    matched=supplemental.get("historical_matched_development",{}).get("paired_counts",{})
    bc_summary=", ".join(f"{k} {v['full']}/{v['n']}" for k,v in bc_result.items())
    conclusions=table(("研究问题","可核验结论"),[
        ("原任务是否成功迁移",f"随机任务 Oracle 工程门 {gate['status']}，通过项见机械验收。"),
        ("布局与源任务是否一致",f"源 RNG 重建并核对 30 个开发目标。实际有效 reset {len(evaluated)} 个，显式 Oracle 重复恢复 {len(replay_errors)} 个。"),
        ("多布局是否真实抓取",f"真实关节覆盖 {joint.get('layouts',0)} 个开发布局。张爪释放 {exercise} 例，独立单指失触释放 {loss_exercise} 例。"),
        ("Oracle 的跨布局表现",f"{dev_oracle.get('full','—')}/{dev_oracle.get('n','—')}。720012 激活后未满足约束创建时的双指条件。"),
        ("历史随机策略能否迁移",f"冻结 30k 数值通过项 {list(inference)}。原生闭环 {trained_hist.get('full','—')}/{trained_hist.get('n','—')}。同源归档开发为 14/30。"),
        ("固定版策略跨任务表现",str(fixed_transfer) if fixed_transfer else "未完成。"),
        ("Isaac 示范的多样性",f"{demonstrations.get('full',0)} 个成功布局，{demo_stats.get('unique_actions',0)} 类实际动作轨迹，{demo_stats.get('unique_achieved',0)} 类达成目标轨迹。"),
        ("BC 的跨布局抓取",bc_summary or ("已完成训练，原生评价尚未完成。" if bc_rows else "训练启动门阻断了闭环结论。" if bc_gate_wait else "未执行。")),
        ("本地资源", "可支持分段原生验证和资源门控制下的实验。低内存触发过回合边界退出，续跑仅补充未完成的验证布局。"),
        ("仍待解决的差异","跨引擎接触、约束断裂力和控制追踪。原封存终测与 LP3 保护性 RL 保持独立。"),
    ])
    md("LP4_FINAL_REPORT","LP4 NeedlePickOrg3B 迁移及策略验证",
       f"Oracle 工程门 **{gate['status']}**。Isaac 开发布局 Oracle 完整成功 {dev_oracle.get('full','—')}/{dev_oracle.get('n','—')}，Random {dev_random.get('full','—')}/{dev_random.get('n','—')}。30 个源几何布局已重建，实际 reset 及完整抓取证据按逐布局日志核验。",
       conclusions,
       policy_table(compare),
       "本地迁移保留 PSM、原针碰撞体和托盘。源 ECM、相机、目标可视球及装饰桌面未加载。针 marker 的沉降差异与 fixed joint 断裂力仍属于跨引擎限制。LP4 继续使用原奖励、动作和源分布。工程链路通过、原 Oracle 性能与学习策略性能分别统计。LP3 与历史工件保护状态见验收表。",
       "、".join(link(f"reports/lp4/{name}.md",label) for name,label in (
         ("STAGE_LP4_ACCEPTANCE","完整验收表"),("LP4_TASK_EQUIVALENCE","任务契约"),("LP4_LAYOUT_FAILURE_ANALYSIS","失败阶段"),
         ("LP4_ZERO_SHOT_RESULTS","历史 Actor"),("LP4_BC_TRAINING","BC"),("LP4_RL_INTEGRITY","DDPG/HER"),
         ("LP4_RESOURCE_BENCHMARK","资源"),("BLOCKERS","未完成项"))))

if __name__=="__main__":
    run()
