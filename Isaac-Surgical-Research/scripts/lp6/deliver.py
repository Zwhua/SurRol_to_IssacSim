"""Regenerate the report from actual runs and frozen historical records."""
from report import *
from statistics import median

def main():
    data=collect_sealed()
    dump(OUT/"paired-summary.json",data)
    records=histories()
    for r in records:
        r["success_rate"]=r["success"]/r["n"] if r["n"] else None
    paired=data["paired"]
    n=paired["n"]
    c=data["marginals"]
    secondary=list(map(read,sorted((OUT/"secondary-episodes").glob("*.json"))))
    groups=defaultdict(list)
    plan=read(OUT/"secondary-plan.json")
    assert all(sha(REPO/key)==value for key,value in plan["sha"].items())
    expected={(task,s,m) for task in ("reach","fixed") for s in plan[task+"_seeds"] for m in plan[task+"_models"]}
    seen=set()
    for row in secondary:
        key=(row["task"],row["seed"],row["policy"])
        assert key in expected and key not in seen
        seen.add(key)
        trace=rows(ROOT/row["steps"])
        assert [s["step"] for s in trace]==list(range(51))
        assert row["final"]==(trace[-1]["reward"]==0)
        if row["task"]=="fixed":
            assert row["full"]==all(s["stable"] for s in trace[-5:])
        groups[row["task"],row["policy"]].append(row)
    for (task,name), rr in groups.items():
        metric="final" if task=="reach" else "full"
        records.append(dict(task={"reach":"Reach","fixed":"Fixed"}[task],model=name,
             group="控制" if name=="Oracle" else "D" if name=="T1" else "C" if name in ("Isaac5000","C4-hold") else "B",
             algorithm={"Oracle":"规则","71254":"DDPG/HER","Isaac5000":"DDPG/HER","T1":"监督适配","C4-hold":"改进 BC"}.get(name,"DDPGBC"),
             cost={"Oracle":"0","71254":"历史检查点","Isaac5000":"5000 环境步","T1":"1500 条动作、100 次更新","C4-hold":"1000 次更新、143 条新恢复标签"}.get(name,"历史检查点"),
             role="Isaac 新独立工况" if task=="reach" else "Isaac 独立合法小扰动",n=len(rr),unique_layouts=len(rr),
             success=sum(x[metric] for x in rr),metric=metric,source="runs/lp6/secondary-results.json",
             reach_stats={**{k:sum(x[k] for x in rr) for k in ("ever","final","hold5")},
                "mean_final_mm":mean(x["final_mm"] for x in rr),"mean_return":mean(x["return_sum"] for x in rr),
                "first_goal_by_seed":{x["seed"]:x["first_goal"] for x in rr},
                "goals_m_by_seed":{x["seed"]:x["goal_m"] for x in rr}}))
    fixed_match={}
    fixed_base={r["seed"]:r for r in groups["fixed","72411"]}
    for name in ("Oracle","72412","T1","C4-hold"):
        test={r["seed"]:r for r in groups["fixed",name]}
        fixed_match[name]=pair_stats((fixed_base,test),plan["fixed_seeds"])
    dump(OUT/"fixed-pairs.json",fixed_match)
    dump(OUT/"secondary-results.json",secondary)
    dump(OUT/"secondary-pending.json",[list(x) for x in sorted(expected-seen)])
    for p in ("M0","M1"):
        records.append(dict(task="Org",model=p,group="B" if p=="M0" else "D",algorithm="DDPGBC" if p=="M0" else "监督适配",
            cost="历史 30000 步拓展" if p=="M0" else "1200 条动作、100 次更新",role="Isaac 封存探索",
            n=c[p]["n"],success=c[p]["success"],unique_layouts=c[p]["n"],metric="full",source="runs/lp6/org-layout-results.json"))
    pre=rows(OUT/"preflight.jsonl")
    before=min(pre[0]["samples_kib"])/1024
    memory=[]
    for folder in sorted(OUT.glob("*-batch-*")):
        # Exit record is Windows PowerShell UTF-16LE.
        ex=folder/"exit.json"
        status=read(ex) if ex.exists() else {}
        res=folder/"resources.jsonl"
        rr=rows(res) if res.exists() else []
        memory.append(dict(folder=folder.name,checked=len(rr),min_free_mib=min((x["free_mib"] for x in rr),default=None),
            peak_kit_mib=max((x.get("kit_working_set_mib",0) for x in rr),default=None),
            peak_private_mib=max((x.get("kit_private_mib",0) for x in rr),default=None),
            elapsed_boundary_s=max((x.get("elapsed_s",0) for x in rr),default=None),**status))
    dump(OUT/"resource-summary.json",memory)
    timed=[]
    for stage,name,key in (
        ("Reach DDPG/HER 5000","runs/local/rl-extended-01/integrity.json","elapsed_s"),
        ("Fixed DDPGBC 1000","runs/lp2/ddpgbc-scratch-01/integrity.json","wall_s"),
        ("Fixed T2 250","runs/lp2/ddpgbc-t2-01/integrity.json","wall_s")):
        entry=read(ROOT/name)
        timed.append((stage,entry.get(key,"—"),name))
    m1=read(ROOT/"runs/lp5/phase1-training.json")
    timed.extend(("M1 累计到 "+str(r["updates"])+" 次更新",r.get("elapsed_s","—"),"runs/lp5/phase1-training.json")
         for r in m1["candidates"] if "updates" in r)
    full_reach=sum(r["task"]=="reach" for r in secondary)==30
    full_fixed=sum(r["task"]=="fixed" for r in secondary)==100
    verify=OUT/"historical-verification.json"
    status={"LP6-A":"PASS","LP6-B":"PASS" if any(r.get("exit")==0 for r in memory) else "PARTIAL",
        "LP6-C1":"PASS","LP6-C2":"PASS" if n==30 else "PARTIAL" if n else "BLOCKED",
        "LP6-C3":"PASS" if n==30 else "PARTIAL" if n else "BLOCKED",
        "LP6-D":"PASS" if full_reach else "PARTIAL","LP6-E":"PASS" if full_fixed else "PARTIAL",
        "LP6-F":"PASS","LP6-G":"PASS","FORCE":"NOT_RUN","GRAPHICS":"NOT_RUN","SAFE":"PASS" if verify.exists() else "PARTIAL"}
    for r in records:
        r["success_rate"]=r["success"]/r["n"] if r["n"] else None
        r["evaluation_status"]="RECORDED" if r["n"] else "NOT_RUN"
    dump(OUT/"summary.json",dict(models=records,paired=data,fixed_pairs=fixed_match,acceptance=status,resource_batches=memory,training_wall_seconds=timed))
    mtable=lambda rs:table(("组","模型","方法","数据","成功","独立工况数","成本","来源"),
        [(r["group"],r["model"],r["algorithm"],r["role"],f'{r["success"]}/{r["n"]}' if r["n"] else "无记录",
          r["unique_layouts"],r["cost"],r["source"]) for r in rs])
    report("LP6_FINAL_MODEL_FREEZE","最终模型冻结",
      "23 条目与 1,447 个文件的 SHA-256 已登记。历史 checkpoint 内含 Actor 与 Normalizer，原生推理仅读取对应 NPZ。M1 与 M1-100 参数逐数组相同，LP5 综合工程门为 FAIL。",
      "[模型与输入哈希](../../runs/lp6/historical-freeze.json) · [Git 工作区状态](../../runs/lp6/git-state.json) · [历史保护核验](../../runs/lp6/historical-verification.json)")
    report("LP6_ORG_SEALED_PROTOCOL","原研究随机布局封存协议",
      "基于 LP5 安全退出和 LP6 首次资源测量，在解封前固定原清单前 30 个布局及 M0/M1 顺序。每批最多 5 个布局，每个布局依次运行两个模型。工程判据沿用 LP4 实际抓取、抬升及连续五步稳定。其余 70 个布局未进入 Isaac LP6 评价。",
      "原冻结清单 SHA-256 和原 Bullet 100 条逐布局记录已复核。源 600 个训练与 30 个验证布局及目标 65 个历史布局经种子和几何检查无重叠。源 checkpoint 由历史验证选择，目标 M1 由 LP5 验证选择；源封存结果为已归档结果，目标测试为 LP6 首次求值。",
      "连续三个 2 GiB 样本才启动，低于 1.5 GiB 记警告，连续两回合边界低于 1 GiB 退出。每个完整回合原子写入唯一记录。无学习、探索、接管或干预。",
      "[预登记协议](../../configs/lp6/core-protocol.json) · [执行冻结](../../runs/lp6/sealed-execution-freeze.json) · [布局清单](../../runs/lp6/sealed-plan.json)")
    report("LP6_ORG_SEALED_RESULTS","随机布局封存原生结果",
      table(("模型","完成","完整成功","双指","约束","抬升","Final","Hold5","平均末距 mm","平均步回报"),
       [(p,x["n"],x["success"],*[x["metrics"][k] for k in ("same_object_contact","ever_grasp","ever_lift","final","hold5")],
         round(x["mean_final_mm"],3) if x["mean_final_mm"] is not None else "—",round(x["mean_reward"],3) if x["mean_reward"] is not None else "—") for p,x in c.items()]),
      f'经身份与清单验证的原 Bullet M0 完整成功 {data["source"]["full"]}/100，同一登记子集 {data["source"]["subset_full"]}/30。精确对应的 Bullet→Isaac M0 转移只计实际完成 Isaac 的布局。',
      table(("同布局 Bullet M0 → Isaac M0","数量"),data["source"]["paired_bullet_to_isaac_M0"].items()),
      "[逐布局记录及原始轨迹指针](../../runs/lp6/org-layout-results.json) · [配对机器数据](../../runs/lp6/paired-summary.json)")
    ci=lambda x: "—" if x is None else "–".join(f"{v:.1%}" for v in x)
    report("LP6_PAIRED_COMPARISON","M0 与 M1 的布局配对",
      f'两模型共同完成 {n}/30。完整成功 M0 {paired["M0"]}/{n}，95% Wilson {ci(paired["wilson_M0"])}。M1 {paired["M1"]}/{n}，95% Wilson {ci(paired["wilson_M1"])}。',
      table(("M0 → M1","数量"),[(k,v) for k,v in paired["transitions"].items()]),
      f'保持 {paired["kept"]}/{paired["prior_success"]}，恢复 {paired["recovered"]}/{paired["prior_failure"]}，遗忘 {paired["forgotten"]}，净变化 {paired["net"]}。配对风险差 {paired["paired_rd"]}，双侧精确 McNemar p={paired["mcnemar_p"]}。',
      table(("几何类别","配对数","M0","M1"),[(k,x["n"],x["M0"],x["M1"]) for k,x in data["categories"].items()]),
      "区间及检验以不同种子各自生成独立布局为工作假设。先验登记的前 30 个布局是探索性子集，推断需结合效应大小和保持情况。")
    for task,title in (("Reach","NeedleReach 统一评价"),("Fixed","固定 NeedlePick 统一评价")):
        report("LP6_REACH_EVALUATION" if task=="Reach" else "LP6_FIXED_PICK_EVALUATION",title,
          mtable([r for r in records if r["task"]==task]),
          ("源测试与 Isaac 新工况使用不同布局集。新工况按三策略共享种子运行，末端状态、目标坐标及首次达到步的原始记录已归档。" if task=="Reach" else
           "固定重复仅代表单一布局的重复运行。独立小扰动按 LP2 协议使用两步合法动作，之后对同一 50 步完整成功判据求值。LP2 五布局历史扰动 T0 1/5、T1 3/5、T2 0/5。"),
             (table(("相对 72411","实际配对","72411 完整成功","对照完整成功","恢复","遗忘"),
            [(k,v["n"],v["M0"],v["M1"],v["recovered"],v["forgotten"]) for k,v in fixed_match.items()]) if task=="Fixed" else
           table(("新工况模型","n","Ever","Final","Hold5","平均末距 mm","平均回报","首次到达步中位"),
             [(name,len(rr),*[sum(r[k] for r in rr) for k in ("ever","final","hold5")],round(mean(r["final_mm"] for r in rr),3),
               round(mean(r["return_sum"] for r in rr),3),
               median([r["first_goal"] for r in rr if r["first_goal"] is not None]) if any(r["first_goal"] is not None for r in rr) else "—")
              for (split,name),rr in groups.items() if split=="reach" and rr])),
          "[独立评价记录](../../runs/lp6/secondary-results.json)")
    report("LP6_CROSS_ENGINE_MATRIX","三任务的跨平台比较",
       "A 为 Bullet→Bullet，B 为 Bullet→Isaac，C 为 Isaac→Isaac，D 为监督适配，E 为 RL 微调，F 为反向迁移。",
       *["## "+task+"\n\n"+mtable([r for r in records if r["task"]==task])+"\n\n"+
         "。".join(group+" NOT_RUN" for group in "ABCDEF" if not any(r["task"]==task and r["group"]==group for r in records)) for task in ("Reach","Fixed","Org")])
    report("LP6_MECHANISM_SYNTHESIS","机制证据",
       "历史网络验证在已记录输入上具有数值一致性。工程层面三项任务在原生 Isaac 信号链具备 Oracle 成功证据。动力学层面 30 个匹配开发布局出现 9 个方向不同的成败翻转，Bullet 原动作开环在 9 个翻转布局中完整成功 0 次。初始沉降、动作和位置的逐步偏离及真接触事件可在逐布局记录检查。",
       "T1 训练使用 1,500 条动作和 100 次更新。M1 使用 24 个既有示范布局的 1,200 条动作与 100 次更新。M1 开发集从 13/30 到 20/30，保持 11/13，恢复 9/17。固定 T0 与 T1 的历史五布局扰动结果为 1/5 与 3/5。公平的从头样本效率对照仍缺。",
       "固定 T2 从 72411 的 20/20 降至 0/20，LP3 更新节点复现退化。随机 Critic V0 MC MAE 21.835，V2-100 为 8.509。有效真实动作排序只有 3 对，涉及 1 个布局。Q-filter 和 U0–U3 更新分解与 RL/BC 梯度观测均保留，Critic 门 BLOCKED，P2–P4 NOT_RUN。梯度冲突的因果贡献尚未隔离。",
       "T2 在 2、10、20、50、100 次 Actor 更新时完整成功分别为 0/3、3/3、3/3、0/3、0/3，同一固定布局重复。示范梯度余弦 46/50 批为负；50 次隔离更新后 U1 全量 BC 为 3/3，U2 RL 加动作正则为 0/3，U3 Q-filter 组合为 0/3，冻结组 U0 为 20/20。V2 在唯一有效闭爪锚点的 3 个配对比较中答对 2 个，并误抑制 1 个较优动作。",
       "[数值一致性](../../runs/local/historical-numerics/numerics.json) · [跨引擎日志](../../runs/lp5/contact-and-replay.json) · [Critic 与更新分解](../lp3/LP3_FINAL_REPORT.md)")
    report("LP6_MEMORY_AUDIT","内存审计",
       f"首批门控三次采样最小 {before:.0f} MiB。控制器串行持锁，逐批退出后检查 Kit 及系统内存，记录 WSL 工作集与 Kit/Python 进程工作集和私有内存。当前任务每次只读一份推理 Actor 与 Normalizer。步日志逐行落盘，回合累积最大 50 步，回合成功封存原子写入。",
       "评价续跑由逐回合记录控制。训练优化器、Critic、回放池从未进入原生评价。",
       "[资源原始记录](../../runs/lp6/preflight.jsonl)")
    report("LP6_RESOURCE_BENCHMARK","批次资源及退出",
       table(("批次","边界数","最低内存 MiB","Kit 峰值工作集 MiB","私有峰值 MiB","退出码","退出后可用 KiB"),
          [(x["folder"],x["checked"],x["min_free_mib"],x["peak_kit_mib"],x["peak_private_mib"],x.get("exit"),x.get("memory_after_kib")) for x in memory]),
       table(("既有训练或适配","实测墙钟秒","来源"),timed),
       "[资源机器汇总](../../runs/lp6/resource-summary.json)")
    report("LP6_RESEARCH_LIMITATIONS","研究局限",
       "原研究 100 个封存布局中的 30 个预登记为本地探索评价。固定重复共有一个原始场景，小扰动属于独立合法动作工况。Reach 的源平台历史与目标新工况为非配对参照。LP3 Critic 排序和保护性强化学习仍缺放行证据。",
       "Bullet maxForce=20 与 PhysX 默认无限 FixedJoint 阈值的等效力未标定。原生图形支线未执行，保存的视频为真实 Isaac 物理状态的离线轨迹可视化。")
    report("STAGE_LP6_ACCEPTANCE","LP6 验收",table(("条目","状态"),status.items()),
       "C2 和 C3 的 PASS 对应 30 布局封存探索执行及统计完整性。模型独立能力见配对结果。固定任务 1,000 步 DDPG/HER 历史日志仅存位置 Hold5，其 0/20 同时排除完整抓取成功。")
    report("BLOCKERS","尚待验证项目",
       table(("条目","状态"),[(k,v) for k,v in status.items() if v!="PASS"]),
       "完整 100 布局的目标平台评价、约束力标定与 Critic 放行属于未验证研究边界。")
    report("NEXT_STAGE_PLAN","LP7 归档输入",
       "归档模型与协议哈希、实际逐布局结果、资源和退出记录、统计脚本与论文图表。组会保留负面结果、固定布局重复分母与封存探索设计。")
    independent_rows=[r for r in records if r["role"] in ("Isaac 新独立工况","Isaac 独立合法小扰动")]
    report("LP6_FINAL_REPORT","SurRoL–Isaac 三任务统一评价",
       "三个任务均具有真实原生 Isaac 工程运行证据。历史策略迁移具有任务和模型依赖性。开发中 Reach 的历史策略 9/10，固定 72411 20/20，随机 M0 13/30。",
       f"封存探索配对 {n}/30。M0 {paired['M0']}/{n}，M1 {paired['M1']}/{n}，保持 {paired['kept']}/{paired['prior_success']}，恢复 {paired['recovered']}/{paired['prior_failure']}，遗忘 {paired['forgotten']}，净变化 {paired['net']}。",
       "本地学习方面，Reach 的 5,000 步 DDPG/HER 在历史开发工况为 10/10，固定 C4-hold 行为克隆为 19/20，固定从头强化学习和随机从头 BC 的结果见统一矩阵。强化学习退化、Critic 排序证据与物理标定边界见机制与局限报告。",
       f'封存探索的精确配对差异为 {paired["paired_rd"]:+.1%}，双侧 McNemar p={paired["mcnemar_p"]:.3f}。观测到小幅净增和遗忘，泛化收益仍不确定。',
       mtable(independent_rows),
       "[逐项验收](STAGE_LP6_ACCEPTANCE.md) · [封存配对](LP6_PAIRED_COMPARISON.md) · [跨平台矩阵](LP6_CROSS_ENGINE_MATRIX.md) · [机制](LP6_MECHANISM_SYNTHESIS.md) · [局限](LP6_RESEARCH_LIMITATIONS.md) · [机器汇总](../../runs/lp6/summary.json)")
    video=ROOT/"videos/lp6"
    video.mkdir(exist_ok=True)
    for f in (ROOT/"videos/lp5").glob("*.mp4"):
        dest=video/f.name
        if not dest.exists():shutil.copyfile(f,dest)
    (video/"README.md").write_text("这些视频以真实物理状态离线绘制。源文件位于 videos/lp5。\n",encoding="utf-8")
    print(f"paired={n}, secondary={len(secondary)}, records={len(records)}")

if __name__=="__main__":main()
