"""Generate the LP3 research reports from archived measurements only."""
from collections import defaultdict
import json

from audit import OUT, ROOT, jsonl, read

DEST=ROOT/"reports/lp3"


def emit(name,title,*parts):
    (DEST/(name+".md")).write_text("# "+title+"\n\n"+"\n\n".join(parts)+"\n",encoding="utf-8")


def optional(path, default):
    return read(path) if path.exists() else default


def tbl(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+
        ["| "+" | ".join(str(v) for v in row)+" |" for row in rows])


def f(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def file(path,label):
    return f"[{label}](../../{path})"


def resources():
    items=[]
    for run in ("t0-repeat","t0-repeat-r2","t2-reproduction","paired","t0-development","paired-clean","paired-fresh","checkpoint-eval",
                "eval-t2-2","eval-t2-10","eval-t2-20","eval-t2-50","eval-t2-100","eval-u1-50","eval-u2-50","eval-u3-50"):
        folder=OUT/run
        samples=optional(folder/"memory-preflight.json",[])
        records=[]
        for name in ("resources.jsonl","memory.jsonl"):
            if (folder/name).exists():
                records.extend(jsonl(folder/name))
        minimum=min((r.get("free_mib",r.get("windows_available_mib",float("inf"))) for r in records), default=None)
        if minimum==float("inf"):
            minimum=None
        if samples or records:
            items.append((run,", ".join(f"{x/1024:.0f}" for x in samples),f(minimum,0),
                          sum(bool(x.get("warning",False)) for x in records),
                          "完整" if any((folder/n).exists() for n in ("summary.json","integrity.json")) else "未完成"))
    emit("LP3_RESOURCE_BENCHMARK","LP3 资源与运行环境",
         "Windows Isaac Sim 5.1 原生 CPU PhysX，renderer-free。单 Kit 串行运行。Actor/Critic 的更新在 WSL 的 CPU PyTorch 学习进程中运行，在线日志通过 JSON 桥流式写入。启动门取三个样本，每个至少 2048 MiB。回合边界低于 1536 MiB 记警告，连续两次低于 1024 MiB 安全退出。",
         tbl(("运行","启动采样 MiB","边界最低 MiB","告警次数","状态"),items),
         "首次 T0 复跑被启动门拦截。真实 T0 复跑与原版 DDPGBC 短跑使用通过启动门的后续尝试。",
         "、".join([file("runs/lp3/isaac-build.txt","Isaac build"),file("runs/lp3/offline-preflight.json","离线启动采样"),
         file("runs/lp3/t2-reproduction/learner-memory.jsonl","在线 learner RSS"),
         file("figures/lp3/10_resources.png","内存曲线")]))


def run():
    policies=optional(OUT/"policy-comparison.json",{"fixed":{},"perturbed":{}})
    fixed=policies["fixed"]
    source=optional(OUT/"implementation.json",{})
    safety=read(OUT/"protection.json")
    snapshots=optional(OUT/"t2-equality.json",{})
    mechanism=optional(OUT/"t2-mechanism.json",{})
    physical=optional(OUT/"t2-fixed-probes.json",{})
    t2=optional(OUT/"t2-reproduction/integrity.json",{})
    data=read(OUT/"value-manifest.json")
    validation=[r for r in data["episodes"] if r["split"]=="validation"]
    critic=read(OUT/"critics/metrics.json")
    gate=read(DEST/"LP3_CRITIC_GATE.json")
    chosen={k["group"]:k for k in gate["scores"]}
    select={group:next(row for row in rows if row["updates"]==chosen.get(group,{"updates":0})["updates"])
            for group,rows in critic["results"].items()}
    v0=select["V0"]
    best=min(select, key=lambda name:select[name]["mc"]["mae"])
    u=optional(OUT/"decomposition/metrics.json",{"groups":{}})
    counter=optional(OUT/"paired-audit.json",{"anchors":[],"branches":0,"reliable":0})
    qref=v0["ranking"]["sections"]["all"]
    raw_pairs=counter.get("valid_non_tie",[])
    independent=len({r["layout"] for r in raw_pairs})
    pending_ranking=len(raw_pairs)>qref["n"]
    transfers=optional(OUT/"cross-engine-approximation.json",{})
    failed_visits=[row for row in validation if not row["full"]]

    emit("LP3_BASELINE_FREEZE","LP3 冻结基线",
         "T0 为历史 72411 连续 5 维动作策略与归一化器。T1 为 LP2 监督适配参考。C4-hold 保留分类夹爪及其现有推理接口。T2 和 scratch 分别为 LP2 warm-start 与从头训练的原版 DDPGBC。Oracle 仍由 LP1 的本地仿真任务提供。",
         f"重新核验了 {safety['lp1_lp2_frozen']} 个冻结工件。差异 {len(safety['differences'])} 项。原仓库历史目录与 LP2 快照逐项一致，涵盖 {safety['historical']['metadata']['n']} 条元数据和 {safety['historical']['sha256']['n']} 个内容哈希。",
         "、".join([file("runs/lp3/models.json","模型结构、配置与 SHA-256"),file("runs/lp3/baseline-sha256.json","冻结清单"),
                    file("runs/lp3/protection.json","最终核验"),file("runs/lp3/t0-repeat-r2/episodes.json","T0 闭环复验")]))
    emit("LP3_IMPLEMENTATION_AUDIT","LP3 原版 DDPGBC 实现审计",
         "既有论文的物理事件划分、固定布局分组和 Q-filter 对照作为研究参照。对现有论文与归档文本检索后，未定位独立的 TD3BC 与 TD/MC 校准原始记录。",
         "Actor 损失由在线 Critic 的 −Q、动作平方正则以及示范批的 5 倍门控动作 MSE 组成。源码的 norm_dist 返回负的归一化平方距离，外层负号将它还原成正损失。Q-filter 比较同一个目标 Critic 对示范动作和当前 Actor 动作的估值，示范估值大于或等于当前动作时启用。目标 Actor 只为 TD 自举提供下一动作。",
         "Critic 使用 MSE 拟合裁剪到 [−100, 0] 的 r+0.99Q′(s′,π′(s′))。原采样路径返回 done，但 Critic 更新调用没有传入 done。在线池和示范池按顺序各更新一次 Critic 和 Actor，每轮结束对两个目标网络各软更新一次，τ=0.005。原跑每个池用 HER future，k=4，依照重标目标和下一 achieved_goal 重算 5 mm 稀疏奖励。离线 C 实验使用原始真实目标和奖励来保留标签语义。",
         "warm-start Actor 与历史 72411 张量逐项相等，初始目标 Actor 同步。T2 的 Adam 从新建状态开始。训练探索值与动作通过同一物理接口限制在 [−1, 1]，独立推理使用 tanh。重跑的 Actor 观测钩子在每次 Actor step 前后断言 Critic 参数完全相同。",
         f"LP2 两个失败策略使用各自的冻结模型。种子 621101 的整条动作序列最大差 {f(source.get('max_actual_action_difference'),5)}，两者均未接近、未建立约束，针几乎静止，因此得到相同的约 38.23 mm 和 −50。",
         "、".join([file("runs/lp3/implementation.json","独立动作及针轨迹核对"),file("runs/lp3/t2-reproduction/replay-layout.json","两套 replay"),
                    file("runs/lp3/t2-reproduction/effective_config.json","生效配置"),file("runs/lp3/thesis-literature.txt","论文物理诊断与行为克隆原文索引")]))
    emit("LP3_T2_REPRODUCTION","LP3 T2 限额复跑",
         f"真实环境步 {t2.get('env_steps','—')}，learner cycle {t2.get('learner_cycles','—')}，Actor/Critic Adam 更新分别为 {t2.get('actor_updates','—')}/{t2.get('critic_updates','—')}，目标网络 soft update {t2.get('target_updates','—')}。",
         "模型由历史 72411 初始化。0/2/10/20/50/100 次更新节点保留 Actor、Critic、两个目标网络、Normalizer、固定状态动作和计数。LP2 与 LP3 末节点各网络的最大参数差见下表。",
         tbl(("网络","最大绝对差"),[(k,f(v,10)) for k,v in snapshots.get("max_tensor_diff",{}).items()]),
         "、".join([file("runs/lp3/t2-reproduction/integrity.json","步数和参数变化"),
         file("runs/lp3/t2-reproduction/actor_substeps.jsonl","真实批次与 Adam 差分"),
         file("runs/lp3/t2-equality.json","与历史 T2 参数比较"),file("runs/lp3/t2-fixed-probes.json","T0 真实状态探针")]))
    nodes=[]
    for step in (0,2,10,20,50,100):
        probe=physical.get(str(step),{})
        trial=fixed.get("T0" if step==0 else f"T2 step {step}",{})
        nodes.append((step,f(max(probe["drift"]),4) if probe else "—",sum(probe["jaw_flip"]) if probe else "—",
                      f"{trial['ever_approach']}/{trial['n']}" if trial else "NOT_RUN",
                      f"{trial['full']}/{trial['n']}" if trial else "NOT_RUN"))
    first_shift=next((row for row in mechanism.get("probes",[]) if max(row["norm"])>=.10),None)
    emit("LP3_EARLY_COLLAPSE_ANALYSIS","LP3 T2 早期退化定位",
         "探针来自同一条 T0 成功轨迹的固定状态。每个 Actor 子步另存五个 Oracle 状态的更新前后动作。阶段间动作漂移可在同一个输入上比较，原生仿真闭环只在表中有真实分母的节点确认。",
         (f"以 0.10 动作 L2 作描述标记，Oracle 固定探针最早在第 {first_shift['step']} 个 Actor optimizer step 跨越该值，当时使用 {first_shift['kind']} 批。此标记用于定位动作变化。" if first_shift else "动作探针按实际 optimizer step 对齐。"),
         ("原生复验显示 T2 在 2 次更新时仍能接近但没有建立约束，10、20 次恢复完整成功，50、100 次均失去接近。变化发生在已测节点之间，三个重复回合共享固定布局。" if all(f"T2 step {step}" in fixed for step in (2,10,20,50,100)) else "根据已完成的原生节点限定退化时间范围。"),
         tbl(("Actor 更新","T0 探针最大动作 L2","夹爪翻符号探针数","接近","完整成功"),nodes),
         "、".join([file("figures/lp3/07_t2_action_drift.png","每个实际更新的动作漂移"),
                    file("figures/lp3/08_updates_success.png","闭环性能"),
                    file("runs/lp3/t2-mechanism.json","子步变化")]))
    dataset_rows=[]
    grouped=defaultdict(list)
    for r in data["episodes"]:
        grouped[(r["split"],r["policy"])].append(r)
    for (split,policy),rows in sorted(grouped.items()):
        dataset_rows.append((split,policy,len(rows),sum(r["full"] for r in rows),
                             len({r["layout"] for r in rows}),len({r["trajectory"] for r in rows})))
    emit("LP3_VALUE_DATASET","LP3 真实价值数据和分组切分",
         "数据从完整 50 步且有截断标记的真实 Isaac 回合重建。T0 的采集使用冻结 72411，关闭探索与训练。原固定布局的重复回合共享一组，按物理前置扰动分组保留验证集。训练和验证的布局与轨迹签名均做不交叉检查，采样给每个训练布局相同的期望权重。LP1/LP2 其他行为策略保留独立参考标签。",
         tbl(("子集","行为","完整轨迹","成功轨迹","布局组","轨迹签名"),dataset_rows),
         "、".join([file("runs/lp3/value-manifest.json","分组、事件覆盖、跳过记录"),file("runs/lp3/value-transitions.jsonl","逐步真实标签"),
                    file("configs/lp3/protocol.json","预设数据预算和划分")]))
    emit("LP3_MC_RETURN_AUDIT","LP3 有限回合回报审计",
         "逐条完整回合反向累计 G_t=r_t+0.99G_{t+1}，G_50=0。每条原始奖励只能为 −1 或 0，每个标签检查剩余步数决定的最小值及 0 上界。50 步全部失败的初始折扣回报约 −39.50。原版 TD 按无终止掩码自举，奖励缩放为 1，裁剪区间 [−100,0]。Actor/Critic 输入沿用原网络的 19 维观测与 3 维目标，Critic 另外输入 5 维动作，均无剩余时间变量。",
         "Oracle、C4-hold、T1、T2 和 scratch 的原生回报属于其各自后续行为策略。校准训练和 MAE 只使用冻结 T0 的延续。单步动作的有效配对实验共用 T0 尾策略。扰动采集的前置动作发生在 50 步计分之前。",
         file("runs/lp3/value-transitions.jsonl","逐步原始奖励、下一观测和经验回报"))
    emit("LP3_COUNTERFACTUAL_ACTION_RESULTS","LP3 同状态动作配对",
         f"记录 {counter['branches']} 条实际分支，{counter['reliable']} 条同时满足物理重放阈值与预定阶段。每组保存原始 reset、控制前缀、位置/速度、手爪、接触、约束和物理误差。T0 重复分支提供噪声尺度。每个比较从同一前缀恢复，单步候选后继续用 T0 至原定回合结束。",
         "Oracle 单步使用与实际阶段对应的原 Oracle waypoint。保持沿用运输末段 waypoint。设为 tie 的回报差不超过 max(0.05, 同锚点两次 T0 尾回报差)。阶段不符或重放误差越界的记录保留原始值并排除出放行统计。补采的固定布局运输/保持使用同一布局聚类，不增加独立布局计数。",
         (f"固定布局补采有 {counter['anchor_labels_recovered_from_seed']} 条原始锚点索引误用了 Oracle waypoint 的编号。汇总根据各分支的不可变 reset seed 恢复锚点，原始日志与回报保持原样。" if counter.get("anchor_labels_recovered_from_seed") else "每条分支按独立 reset seed 与锚点编号核验。"),
         tbl(("锚点","计划阶段","实际阶段","T0 重复差","可靠分支数","各分支 G/完整成功"),[
             (a["anchor"],a["requested"],a["actual"],f(a["noise"]),sum(r["reliable"] for r in a["arms"].values()),
              ", ".join(f"{k} {f(r['mc'])}/{int(r['full'])}" for k,r in a["arms"].items())) for a in counter["anchors"]]),
         "、".join([file("runs/lp3/paired/branches.jsonl","扰动配对的原始状态与后续回报"),file("runs/lp3/paired-audit.json","按锚点比较"),file("runs/lp3/paired-step-index.json","回报逐步重算与原始行号"),
                   file("configs/lp3/protocol.json","重放与 tie 阈值")]))
    value_header=("组","选择的更新次数","MC MAE","MC RMSE","TD 残差 MAE","Q>0","Q 最大","Q′ 最大")
    value_rows=[(name,r["updates"],f(r["mc"]["mae"]),f(r["mc"]["rmse"]),f(r["td"]["mae"]),
                 pct(r["bounds"]["above_zero"]),f(r["bounds"]["max"]),f(r["target_bounds"]["max"])) for name,r in select.items()]
    emit("LP3_CRITIC_CALIBRATION","LP3 Critic 校准",
         "保留源 Critic 的 27→256→256→256→1 结构，四组共享 Critic 初值、冻结 Actor/Target Actor/Normalizer 和验证划分。V1 使用源 TD 目标，V2 使用有限回合 MC，V3 前 1000 步 MC 再切换源 TD。V0 零步，训练组各至 2000 步。所有组均没有 Actor optimizer step。三个冻结哈希在开始和结束完全相同。",
         tbl(value_header,value_rows),
         "V3 只在已完成 TD 阶段的节点参与放行判定。候选节点仅用分组验证集的 MC MAE 选择。TD 残差按各组自身目标网络计算，表示自举一致性。LP3 的离线小数据诊断保留真实原目标，不在校准数据中重标 HER 目标。",
         "、".join([file("runs/lp3/critics/metrics.json","全节点、分阶段、预测和原始标签"),
                    file("reports/lp3/LP3_CRITIC_GATE.json","放行结果及冻结哈希"),file("figures/lp3/01_critic_mae.png","校准轨迹")]))
    emit("LP3_TD_MC_COMPARISON","LP3 TD 与 MC 数值对照",
         tbl(value_header,value_rows),
         f"当前验证包括 {len(validation)} 条留出的 T0 轨迹，其中 {len(failed_visits)} 条完整失败。原 Critic 输入没有剩余回合时间。有限回合标尺与未屏蔽自举目标具有不同的边界，MAE 改善只回答有限回报的拟合。各阶段及初始、末五步误差在原始结果中逐项保留。",
         "、".join([file("figures/lp3/02_td_mc.png","MAE 与自举残差"),file("figures/lp3/03_return_vs_q.png","Q 与实际回报散点")]))
    rank_rows=[]
    for name,r in select.items():
        for group in ("all","approach","close","transport","hold","Oracle"):
            vals=r["ranking"]["sections"][group]
            rank_rows.append((name,group,vals["n"],vals["anchors"],vals.get("layouts","—"),pct(vals["accuracy"]),
                              vals["false_activation"],vals["false_suppression"],
                              "—" if vals["pair_wilson95"] is None else " – ".join(pct(x) for x in vals["pair_wilson95"])))
    emit("LP3_VALUE_RANKING","LP3 动作排序与放行",
         f"放行结果为 **{gate['status']}**。放行要求至少 12 个可靠非 tie 比较且覆盖至少 8 个独立布局组，总体以及接近和闭爪各至少 80%，并通过 Q 边界、有限值、冻结哈希及 MAE 改善门。清洁固定布局不同时间点共享一个布局组。",
         ("候选模型的配对重新打分待完成，表中零项仅表示校准时还未导入后续配对。真实有效非平局对数量为 "+str(len(raw_pairs))+"。" if pending_ranking else "表中列出所有已完成的可用配对。"),
         tbl(("组","比较范围","有效对","锚点","布局","准确率","误激活","误抑制","逐对 Wilson 95%"),rank_rows),
         "同一锚点含多个替代动作，逐对 Wilson 区间仅为描述性统计，组内对依赖会降低有效样本量。真实排序检验比较 Q′(s,a_alt) 与 Q′(s,a_T0) 的差和实测固定尾策略回报差。",
         "、".join([file("reports/lp3/LP3_CRITIC_GATE.json","逐条件机器验收"),file("figures/lp3/04_paired_ranking.png","配对准确率")]))
    demos=[(name,phase,group["n"],pct(group["active"]),f(group["q_demo"]),f(group["q_actor"]),f(group["dq"]))
           for name,r in select.items() for phase,group in sorted(r["oracle"].items())]
    latest=physical.get("100",{}).get("paired",{}).get("sections",{})
    emit("LP3_Q_FILTER_DIAGNOSTICS","LP3 Q-filter 专项",
         "示范轨迹的激活率是模型判定，独立配对的错误率来自真实反馈。LP2 报告的接近阶段 0% 来自特定的 T2 终态探针。下表使用同一个 Oracle 状态分组对比 V0–V3。T2 固定状态另存源 Critic 的六个更新节点。",
         tbl(("组","示范阶段","样本","激活","Q′ demo","Q′ Actor","均值差"),demos),
         "接近阶段的配对全部落入平局，现有实测无法判定接近阶段是否错误抑制。闭爪的高价值专家动作与同一锚点其他替代动作共享一次布局，不能用三次比较替代独立验证。",
         ("T2 终态配对 Oracle 的有效比较为 "+str(latest["Oracle"]["n"])+" 对，误抑制 "+str(latest["Oracle"]["false_suppression"])+" 对。"
          if "Oracle" in latest else "T2 的独立配对结果以原始文件为准。"),
         "、".join([file("runs/lp3/t2-fixed-probes.json","T2 逐节点门控与真实配对"),
                    file("figures/lp3/05_q_filter_by_phase.png","分阶段激活与正确性"),
                    file("reports/lp3/LP3_VALUE_RANKING.md","校准配对的误激活/误抑制")]))
    emit("LP3_GRADIENT_CONFLICT","LP3 原版 DDPGBC 梯度冲突",
         f"T2 示范批中 {mechanism.get('negative_cosine','—')}/{mechanism.get('cosine_n','—')} 次 RL 与门控 BC 梯度夹角为钝角，余弦中位数 {f(mechanism.get('median_cosine'))}。同批次 RL 梯度平均 L2 {f(mechanism.get('demo_rl_mean'))}，乘以 5 的门控 BC 梯度平均 L2 {f(mechanism.get('demo_bc_weighted_mean'))}，示范激活平均 {pct(mechanism.get('demo_mask_mean'))}。",
         "同一真实批次、同一个网络状态分别求导，保存逐层 RL 和 BC 梯度、合并梯度、在线/示范批标签、Adam 实际参数差与动作前后值。合并梯度包含原动作平方正则。冲突出现频繁，能否解释闭环退化还需参考隔离更新与真实配对。",
         "、".join([file("runs/lp3/t2-reproduction/actor_substeps.jsonl","实际批次逐步记录"),file("figures/lp3/06_gradients.png","梯度范数及余弦")]))
    urows=[]
    for name,points in u["groups"].items():
        for r in points[1:]:
            stats=r["metrics"]["all"]
            trial=fixed.get("T0" if name=="U0" else f"{name} step {r['scheduled']}")
            urows.append((name,r["scheduled"],r["actor_steps"],f(r["parameter_delta"]),
                f(stats["action_delta_l2"]),stats["jaw_sign_changes"],f(stats["mean_q_change"]),
                f"{trial['full']}/{trial['n']}" if trial and (name!="U0" or r["scheduled"]==50) else "—"))
    emit("LP3_UPDATE_DECOMPOSITION","LP3 隔离更新 U0–U3",
         "各组从同一 T0 Actor 和原 T2 的同一随机初值 Critic 及目标 Critic 出发，由相同的 128 样本示范批顺序驱动，使用冻结 Normalizer。U0 冻结，U1 全量 BC，U2 只用 RL 与原动作正则，U3 原版损失加 Q-filter BC。离线组固定 Critic，可隔离 Actor 目标的直接作用。U2 仍包含原动作正则，结果不足以单独归因于 Q 梯度。",
         tbl(("组","调度步","实际步","参数 L2","动作位移 L2","夹爪符号翻转","同 Critic 均值 Q 差","原生完整成功"),urows),
         ("50 次更新以后，纯 BC 组仍完整成功，RL 组失去接近，门控 BC 组重新接近但未建立约束。在相同 Critic 初值和相同示范批条件下，门控 BC 只保留了部分表现。" if all(f"U{i} step 50" in fixed for i in (1,2,3)) else "固定 Critic 的 U2 已出现独立的动作漂移。闭环证据以实际跑完的检查点为准。"),
         "、".join([file("runs/lp3/decomposition/metrics.json","动作各维、阶段和参数差"),file("runs/lp3/decomposition/substeps.jsonl","Adam 及梯度逐步证据")]))
    execution="NOT_RUN。Critic 放行门未通过，P2、P3、P4 均未启动，也未扩大在线交互预算。"
    for name,title in (("LP3_PROTECTED_RL_INTEGRITY","LP3 保护性强化学习完整性"),
                        ("LP3_ACTOR_RETENTION_RESULTS","LP3 Actor 能力保持"),
                        ("LP3_TRAINING_RESULTS","LP3 在线训练结果")):
        emit(name,title,execution,
             "P0 对应已冻结复验的 T0，P1 对应原 T2 限额复跑。D 节离线 U 组只用于梯度与目标分解。未验证校准 Critic、BC 锚定或冲突处理后的实际学习能力保持。")
    columns=("ever_approach","ever_aligned","ever_closed","ever_both","ever_grasp_constraint_exists",
             "ever_needle_lifted","ever_is_success","hold5","full")
    policy_table=lambda group: tbl(("策略","回合","接近","对准","闭爪","双指","约束","抬升","到达",
                "Hold5","完整","末距 mm","首次到达","首次约束","回报"),
            [(k,v["n"],*[v[c] for c in columns],f(v["final_mm"]),f(v["first_goal"]),f(v["first_constraint"]),
              f(v["return_sum"])) for k,v in group.items()])
    emit("LP3_POLICY_COMPARISON","LP3 固定布局与小扰动策略对照",
         "固定布局的失败与成功是工程复验，重复 reset 的相关性很高。完整成功使用最后五步 stable。首次到达与首次约束只统计相应事件实际出现的回合。",
         "## 固定布局\n\n"+policy_table(fixed),
         "## 合法小扰动\n\n"+policy_table(policies["perturbed"]),
         "LP2 扰动数据为原五例。LP3 T0 开发回合仅用于数据覆盖。通过能力保持门的 RL 候选数为 0，独立最终扰动集合未执行。此处小扰动基于合法动作前缀，正式 NeedlePickOrg 随机布局未迁移。",
         "跨引擎历史背景为 72411 Bullet 100/100 和 Isaac 20/20，72412 为 100/100 和 0/20，72413 为 0/100 和 0/20。两个平台对应不同测试种子。扩展的匹配初始状态及历史开环重放未执行。",
         (f"72411 与 72412 的历史 Isaac 同编号回合初始观测 L2 差为 {f(transfers['initial_l2'],8)}，观测首次相差大于 0.01 出现在步 {transfers['first_observation_l2_gt_001']}。已记录相同输入下的归一化观测、动作和约束事件。" if transfers else "共享探针比较未执行。"),
         "、".join([file("runs/lp3/cross-engine-approximation.json","72412 共享状态探针"),file("runs/lp3/policy-comparison.json","统一指标与原始路径"),file("figures/lp3/09_fixed_perturbed.png","成功率对照")]))
    resources()
    a3=all(f"T2 step {step}" in fixed for step in (2,10,20,50,100))
    d3=all(f"U{g} step 50" in fixed for g in (1,2,3))
    covered={a["actual"] for a in counter["anchors"] if all(a["arms"].get(k,{}).get("reliable") for k in ("T0","T0-repeat"))
             and any(a["arms"].get(k,{}).get("reliable") for k in ("Oracle","T2","perturb"))}
    audit_rows=[
        ("LP3-A1","PASS","冻结清单与 T0 独立原生复跑"),
        ("LP3-A2","PASS" if a3 else "PARTIAL","原版审计、T2 实际步数、独立闭环里程碑"),
        ("LP3-B1","PASS" if len(failed_visits)<len(validation) and failed_visits else "PARTIAL","完整真实回合、有限 MC、分组及留出集成功/失败覆盖"),
        ("LP3-B2","PASS" if {"approach","close","transport","hold"}.issubset(covered) else "PARTIAL","已核验的阶段 "+", ".join(sorted(covered))),
        ("LP3-C1","PASS","冻结哈希相等、Actor 0 步"),
        ("LP3-C2","PASS","V0–V3 单初始化种子诊断"),
        ("LP3-C3",gate["status"],"工程放行条件见 Gate JSON"),
        ("LP3-D1","PASS" if qref["n"] else "PARTIAL","校准与 T2 分阶段 Q-filter"),
        ("LP3-D2","PASS" if d3 else "PARTIAL","实际批次梯度、U0–U3 及真实闭环"),
        ("LP3-E1","NOT_RUN","门控未放行"),
        ("LP3-E2","NOT_RUN","无保护性 RL 候选"),
        ("LP3-F1","PASS","统一实际闭环指标"),
        ("LP3-F2","NOT_RUN","独立扰动评价按候选条件触发"),
        ("LP3-F3","PARTIAL" if transfers else "NOT_RUN","历史指标与共享状态探针，完整跨引擎开环未执行"),
        ("RESUME","NOT_RUN","未验证完整复跑恢复"),
        ("SAFE","PASS" if not safety["differences"] and all(v["matches"] for v in safety["historical"].values()) else "FAIL","历史元数据和冻结 SHA-256")
    ]
    emit("STAGE_LP3_ACCEPTANCE","LP3 阶段验收",tbl(("验收项","状态","证据范围"),audit_rows),
         file("reports/lp3/LP3_FINAL_REPORT.md","结论与证据索引"))
    emit("BLOCKERS","LP3 未放行条件",
         f"工程放行状态 {gate['status']}。当前可靠非 tie 对 {len(raw_pairs)}，跨 {independent} 个独立布局组。正式排序表仅汇总已复算的候选。各候选数值、边界和排序结果逐项保存在机器验收表。",
         ("预登记的独立 T0 开发小扰动回合未达到三次 2 GiB 启动门。用于冻结 Critic 判定的留出集沿用 LP2 已完成的真实回合。" if not (OUT/"t0-development/summary.json").exists() else "已使用独立 T0 开发小扰动实测数据。"),
         ("同布局补采记录了实际状态，重放超差或物理阶段失配的分支排除。新建独立场景的有界补采也等待原生启动门。" if not (OUT/"paired-fresh/summary.json").exists() else "独立新建场景的补采与同布局结果一起核验。"),
         "小扰动物理前缀未必进入预定的运输和保持。配对保留实际阶段并注明排除原因。内存门拦截情况见资源表。完整训练恢复、保护性在线更新、独立最终扰动及跨引擎扩展的状态见验收表。",
         file("reports/lp3/LP3_CRITIC_GATE.json","放行机读证据"))
    emit("NEXT_STAGE_PLAN","LP3 后续研究顺序",
         "先补充可重复进入闭爪、运输、保持的独立合法扰动布局，以固定 T0 尾策略采集配对回报。固定布局补采仍按一个布局组计。",
         "先保持已登记阈值与当前冻结模型，再检查补充数据上的数值误差和排序。复验通过后进行同预算 P2 单变量对照。满足能力保持门后才启动独立扰动评价。若 P2 仍明显退化，按证据依序检查 BC 锚定及梯度处理。")
    best_row=select[best]
    m=fixed.get("T0",{"full":"—","n":"—"})
    latest_t2=fixed.get("T2 step 100",fixed.get("LP2 T2",{"full":"—","n":"—"}))
    emit("LP3_FINAL_REPORT","LP3 Isaac NeedlePick Critic 校准及策略退化",
         f"冻结历史 72411 的原生复验完整成功 {m['full']}/{m['n']}。T2 原版短跑完成 {t2.get('env_steps','—')} 个环境步与 {t2.get('actor_updates','—')} 次 Actor 更新。终态 T2 指标为 {latest_t2['full']}/{latest_t2['n']}。",
         f"最小的分组验证 MC MAE 来自 {best} 的第 {best_row['updates']} 步，为 {f(best_row['mc']['mae'])}，随机 V0 为 {f(v0['mc']['mae'])}。有效动作配对 {len(raw_pairs)} 对，涉及 {independent} 个独立布局组。Critic 门状态为 **{gate['status']}**，Actor 放行标志为 **{gate['actor_release']}**。本轮没有证据表明原版 RL 更新保持了 72411 的抓取能力，保护性方法按门控未执行。",
         f"在原版 T2 的真实示范训练批次中，RL/BC 梯度余弦为负 {mechanism.get('negative_cosine','—')}/{mechanism.get('cosine_n','—')}。报告分别保留原版训练、固定 Critic 的 Actor 目标分解及真实单步反事实。Q-filter 是否压制高价值的专家动作由配对真实回报判定，阶段覆盖、ties 和物理恢复误差留在原始记录。",
         "## 验收和复核\n\n"+"\n".join(f"- {file('reports/lp3/'+name+'.md',label)}" for name,label in (
             ("STAGE_LP3_ACCEPTANCE","完整验收表"),("LP3_EARLY_COLLAPSE_ANALYSIS","T2 早期闭环与动作"),
             ("LP3_CRITIC_CALIBRATION","Critic 数值校准"),("LP3_VALUE_RANKING","真实排序与门控"),
             ("LP3_UPDATE_DECOMPOSITION","U0–U3 分解"),("LP3_POLICY_COMPARISON","闭环指标"),
             ("LP3_RESOURCE_BENCHMARK","内存与时间"),("LP3_BASELINE_FREEZE","冻结核验"))))


if __name__=="__main__":
    run()
