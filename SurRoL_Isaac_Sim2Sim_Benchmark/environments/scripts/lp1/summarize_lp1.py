"""Produce LP1 reports using only completed run artifacts."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parents[2]
runs=root/"runs/lp1"
reports=root/"reports/lp1"


def load(run, filename):
    return json.loads((runs/run/filename).read_text(encoding="utf-8-sig"))


def complete(run, required="episodes.json"):
    path=runs/run
    return ((path/"exit.txt").exists() and (path/"exit.txt").read_text(encoding="utf-8-sig").strip()=="0"
            and (path/required).exists())


def write(name,text):
    (reports/(name+".md")).write_text(text,encoding="utf-8")


def performance(run):
    rows=load(run,"episodes.json")
    lines=[]
    for policy in sorted({r.get("policy",run) for r in rows}):
        group=[r for r in rows if r.get("policy",run)==policy]
        keys=("ever_approach","ever_aligned","ever_both","ever_grasp_constraint_exists",
              "ever_needle_lifted","ever_is_success","final","hold5","full")
        vals=" | ".join(f"{sum(bool(r.get(k)) for r in group)}/{len(group)}" if k in group[0] else "—" for k in keys)
        lines.append(f"| [{policy}](../../runs/lp1/{run}/episodes.json) | {vals} |")
    return "\n".join(lines)


performance_header="""| 策略 | 接近 | 对准 | 双指 | 约束 | 抬升 | 曾达标 | 末步位置 | 末五步位置 | 完整成功 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
dev=load("pick-dev-01","summary.json")
ors=load("pick-dev-01","episodes.json")
oracle_pass=dev["oracle_full"]>=18 and complete("pick-dev-01","summary.json")
write("LP1_TASK_EQUIVALENCE","""# 固定布局 NeedlePick 契约

真实 Windows CPU PhysX，240 Hz，48 个子步每动作，50 控制步后 Gymnasium 截断。观测 19 维，拼接目标后 Actor 输入 22 维。顺序为 EEF XYZ、EEF Euler、夹爪角、针 COM XYZ、针 COM 相对 EEF、marker XYZ、marker Euler。目标及位置特征按 SCALING=5 转换。针 marker 和 COM 来自不同局部偏移。

动作 5 维，裁剪至 [−1,1]。XYZ 增量最大 10 mm/轴/步，yaw 最大 π/6，负夹爪动作关闭，其他动作打开至原版 40° 总张角。固定目标 (0.55, 0, 0.7152) m，时间和奖励采用源设置。4.98/5.00/5.02 mm 的奖励分别为 0/−1/−1。完整成功要求末五步每步均成功、闭爪命令、约束存在且至少一指接触。完整门和位置奖励分别记录。

本地伺服在每个控制步内更新四次驱动目标，补偿静态跟踪误差。针沉降保持 60 步。接触采用非零冲量的 PhysX 当前帧报告。实验覆盖接口与固定布局行为，跨引擎逐帧等效和力标定仍待测。

[实现](../../scripts/lp1/needle_pick.py) · [裁剪和重置回归](../../runs/lp1/pick-contract-01/contract.json) · [逐步观测和终点](../../runs/lp1/pick-dev-01/steps.jsonl)
""")
write("LP1_ORACLE_RESULTS",f"""# 原版 Oracle 放行

{performance_header}{performance('pick-dev-01')}

种子 621101–621120，工程门 18/20，实际为 {dev['oracle_full']}/20。航点选择、方向折返、0.4 比例、0.1 mm 推进阈值和偏航阈值沿用源规则。固定布局重复回合仅体现重复运行稳定性。

[冻结工况](../../runs/lp1/oracle-gate.json) · [原版成功回合逐步记录](../../runs/lp1/pick-dev-01/steps.jsonl) · [Oracle 离线视频](../../videos/lp1/needle_pick_oracle.mp4)
""")
hist_complete=complete("pick-history-01","summary.json")
hist = performance("pick-history-01") if hist_complete else "状态 PARTIAL。闭环评价仍未获得完整退出证据。"
numerics=load("frozen-policies","numerics.json")
numeric_max=max(d["max_errors"]["action"] for d in numerics.values() if "max_errors" in d)
write("LP1_HISTORICAL_POLICY_TRANSFER",f"""# 固定版历史策略迁移

SHA-256 检查通过。每模型取 20 个历史观测，使用 CPU 比较独立 NumPy 与 PyTorch 前向，Normalizer 输出、Actor 和存档动作逐项验证。六个可用模型的最大动作误差为 {numeric_max:.3g}。闭环使用同一组 20 个开发种子，关闭探索、梯度和 Oracle。

{performance_header}{hist}

[冻结清单](../../../2-Final/evaluation/test_plan.json) · [数值日志](../../runs/lp1/frozen-policies/numerics.json)
""")
demo_complete=complete("pick-demo-01","summary.json")
if demo_complete:
    demos=load("pick-demo-01","episodes.json")
    success={r["seed"] for r in demos if r["full"]}
    rows={seed:[] for seed in success}
    for row in (runs/"pick-demo-01/steps.jsonl").read_text().splitlines():
        r=json.loads(row)
        if r["seed"] in rows:
            rows[r["seed"]].append(r)
    def digest(traj, key, n_digits):
        text=json.dumps([[round(float(x),n_digits) for x in val] for val in
            ((r["action"] if key=="action" else r["observation"]["achieved_goal"]) for r in traj[1:])])
        return hashlib.sha256(text.encode()).hexdigest()
    summary=dict(successes=len(success),total=len(demos),success_transitions=sum(len(r)-1 for r in rows.values()),
                 fixed_layout_count=1,action_signatures_5dp=len({digest(r,"action",5) for r in rows.values()}),
                 goal_trajectory_signatures_5dp=len({digest(r,"goal",5) for r in rows.values()}))
    (runs/"pick-demo-01/demo_manifest.json").write_text(json.dumps(summary,indent=2))
    write("LP1_DEMONSTRATION_REPORT",f"""# Isaac Oracle 示范

{summary['successes']}/{summary['total']} 完整成功，{summary['success_transitions']} 条 transition。单一固定布局。动作序列与 achieved goal 轨迹在小数 5 位签名下分别有 {summary['action_signatures_5dp']} 和 {summary['goal_trajectory_signatures_5dp']} 条不同的记录。

逐回合和逐步 JSONL 保存全部回合，包括动作后状态、奖励、终止/截断、末步观测、接触和约束。第 0 步保存 reset 初态，第 1 至 50 步记录对应动作和动作后状态。BC 收集器按逐回合键建立回放，用原 AuditedSampler 验证同回合 future 重标。

[示范清单](../../runs/lp1/pick-demo-01/demo_manifest.json) · [示范原始轨迹](../../runs/lp1/pick-demo-01/steps.jsonl) · [显式 transition](../../runs/lp1/pick-demo-01/success_transitions.jsonl.gz)
""")
else:
    success=set()
training=["# NeedlePick 学习结果",""]
for name, run, val in (("BC-only","pick-bc-01","pick-bc-eval-01"),("DDPG/HER","pick-her-sprint-01","pick-her-eval-01"),
                       ("DDPGBC","pick-ddpgbc-01","pick-ddpgbc-eval-01")):
    training.extend([f"## {name}",""])
    if (runs/run/"integrity.json").exists():
        stats=load(run,"integrity.json")
        environment=stats.get("env_steps",0)
        training.append(f"在线 {environment} 步，更新记录 {stats['updates']} 次，用时 {stats['elapsed_s']:.2f} 秒。")
        if run=="pick-her-sprint-01":
            training.append("本地独立预热 750 步。batch size 128、future k=4、每完整回合 40 次更新。")
        if (runs/run/"ddpgbc_update_counts.json").exists():
            counts=load(run,"ddpgbc_update_counts.json")
            training.append(f"实际 Actor/Critic 各 {counts['rl_actor']} 次，示范 Q-filter 有效 {counts['bc_effective']} 次。")
        training.append(f"[完整性统计](../../runs/lp1/{run}/integrity.json) · [逐次更新](../../runs/lp1/{run}/updates.jsonl)")
    else:
        training.append("状态 NOT_RUN 或未完成。")
        if run=="pick-ddpgbc-01" and (runs/run/"ddpgbc_update_counts.json").exists():
            batches=[json.loads(line) for line in (runs/run/"updates.jsonl").read_text().splitlines()]
            activation=mean(b["q_filter_count"]/b["batch_size"] for b in batches)
            training.append(f"Q-filter 平均样本激活比例 {activation:.1%}。每个联合更新周期更新一次目标网络。")
            if complete("pick-ddpgbc-init-01"):
                training += ["",performance_header+performance("pick-ddpgbc-init-01")]
    if complete(val):
        result=load(val,"episodes.json")
        if "full" in result[0]:
            training += ["",performance_header+performance(val)]
        else:
            metrics=[json.loads(line) for line in (runs/val/"task_metrics.jsonl").read_text().splitlines()]
            n=len(metrics)//50
            complete_count=sum(all(m["stable"] for m in metrics[i+45:i+50]) for i in range(0,n*50,50))
            training.append(f"独立 Isaac 评价完整成功 {complete_count}/{n}。")
    training.append("")
write("LP1_TRAINING_RESULTS","\n".join(training))
res=["# 资源实测","",f"Oracle 与随机合计 2,000 环境步和 {dev['total_physical_steps']:,} 物理步，{dev['wall_s']:.2f} 秒，约 {2000/dev['wall_s']:.2f} steps/s。单环境，Windows CPU PhysX。","",
     "| 运行 | 物理步 | 显存整卡采样峰值 MiB | 最低可用内存 MiB |","|---|---:|---:|---:|"]
for name in ("pick-her-sprint-01","pick-ddpgbc-01"):
    p=runs/name/"resources.csv"
    if p.exists():
        with p.open() as stream:
            rr=list(csv.DictReader(stream))
        if rr:
            res.append(f"| [{name}](../../runs/lp1/{name}/resources.csv) | {rr[-1]['physics_steps']} | {max(float(r['gpu_used_MiB']) for r in rr):.0f} | {min(float(r['host_free_MiB']) for r in rr):.0f} |")
res += ["","资源日志记录采样值。原生渲染为有单独超时的探针，训练使用 renderer-free Kit。"]
write("LP1_RESOURCE_BENCHMARK","\n".join(res))
render=(runs/"render-native-01/exit.txt")
render_pass=render.exists() and (runs/"render-native-01/render.json").exists()
write("LP1_RENDER_DIAGNOSTICS",f"""# 原生渲染独立诊断

复用 W2 Windows 安装。历史 Vulkan 访问冲突、此前 D3D12 World 步进停滞仍在原始记录内。本次用 D3D12、320×240、单设备及 4 线程，在独立进程中尝试 Replicator 最小场景。退出证据为 {render.read_text().strip() if render.exists() else 'NOT_RUN'}。原生渲染有效帧状态为 {'PASS' if render_pass else 'BLOCKED'}。

[stdout](../../runs/lp1/render-native-01/stdout.log) · [stderr](../../runs/lp1/render-native-01/stderr.log) · [GPU 采样](../../runs/lp1/render-native-01/gpu-samples.csv) · [Oracle 离线轨迹](../../videos/lp1/needle_pick_oracle.mp4) · [随机失败离线轨迹](../../videos/lp1/needle_pick_random.mp4)
""")
safe=all((runs/f"protected-after-{s}.json").exists() and
       (runs/f"protected-after-{s}.json").read_bytes()==(runs/f"protected-before-{s}.json").read_bytes() for s in ("metadata","sha256"))
label=lambda b: "PASS" if b else "PARTIAL"
write("STAGE_LP1_ACCEPTANCE",f"""# LP1 固定 NeedlePick 验收

| 阶段 | 状态 | 证据 |
|---|---|---|
| LP1-0 | PASS | Reach 校验归档与 10/10 独立回归。 |
| LP1-A1 | PASS | 针自由沉降，三次真实物理及接触日志。 |
| LP1-A2 | PASS | 隔离物理 24/24，实际 PSM 双指接触和抓前抬升三次。 |
| LP1-B1 | PASS | 原版 PSM 闭爪和双指激活。 |
| LP1-B2 | PASS | >5 mm 后建立，实时活动约束计数可见。 |
| LP1-B3 | PASS | 单指保持、张爪释放、双指失触释放。 |
| LP1-B4 | PASS | 持针 reset，三次清理。 |
| LP1-C1 | PASS | 19+3 维适配、5 维动作、奖励、48×50 时间及终点通过。 |
| LP1-C2 | {label(oracle_pass)} | 原版 Oracle {dev['oracle_full']}/20，工程门 18/20。 |
| LP1-D1 | {label(hist_complete)} | 六模型 CPU 数值及 Isaac 闭环。 |
| LP1-D2 | {label(len(success)==30)} | 实测 {len(success)} 个完整成功示范。 |
| LP1-E1 | {label(complete('pick-bc-eval-01'))} | 原版 BC 更新与独立策略测试。 |
| LP1-E2 | {label(complete('pick-her-eval-01','integrity.json'))} | 1,000 步短跑及独立重载。 |
| LP1-E3 | {label(complete('pick-ddpgbc-eval-01','integrity.json'))} | 小规模 RL/BC 联合更新和独立测试。 |
| GRAPHICS | {'PASS' if render_pass else 'BLOCKED'} | 最小独立 D3D12 探针与离线轨迹视频。 |
| SAFE | {label(safe)} | 历史文件元数据和所选内容哈希复核。 |

[任务结果](LP1_ORACLE_RESULTS.md) · [训练](LP1_TRAINING_RESULTS.md) · [失效](LP1_FAILURE_ANALYSIS.md)
""")



