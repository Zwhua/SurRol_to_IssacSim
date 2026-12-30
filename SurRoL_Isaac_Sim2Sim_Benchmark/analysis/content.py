from pathlib import Path as P
import json,csv,statistics as st
def data(k):return list(csv.DictReader(open('evaluation_results/'+k+'.csv',encoding='utf-8-sig')))
def write(name,text):P(name+'.md').write_text(text.strip()+'\n',encoding='utf8')
rows=data('train')
train=[]
for t,task in zip('RFP',['到达','固定抓取','随机抓取']):
 for p,sim in zip('BI',['Bullet','Isaac']):
  g=[x for x in rows if x['platform']==p and x['task']==t]
  if len(g)!=3 or not all(int(x['test_n']) for x in g):continue
  r=[100*int(x['test_success'])/int(x['test_n']) for x in g]
  sec=[float(x['seconds']) for x in g]
  train.append(f"{task} {sim} 每种子测试 {g[0]['test_n']} 次，成功率依次为 {r[0]:.0f}%、{r[1]:.0f}%、{r[2]:.0f}%。均值 {st.mean(r):.1f}% ± {st.stdev(r):.1f} 个百分点，千步用时 {st.mean(sec):.1f} ± {st.stdev(sec):.1f} 秒。")
items=[]
def add(name,title,lead,body,fig,source):
 items.append(dict(title=title,lead=lead,body=body,fig=fig,source=source))
 write(name,'# '+title+'\n\n'+lead+'\n\n'+body+'\n\n证据见 '+source)
add('EXECUTIVE_SUMMARY','SurRoL 策略迁移到 Isaac Sim 后的表现','到达任务保留 96.5% 的成功率。随机抓取保留 57.0%，原成功工况中有 47.4% 仍然成功。','本次研究跟踪同一台手术机械臂完成两类操作。到达只要求末端对准一个空间目标。抓取还要让双指接触同一根针，提起并持针到达目标。我们把在 PyBullet 中训练好的网络原样放到 Isaac Sim 中，逐个对照相同的任务输入，考察哪些仿真工况发生改变。固定抓取对初态和重置过程敏感，单次和重复结果需要一起看。研究状态为 PARTIAL，结论只覆盖所测仿真设置。','01_framework','FINAL_RESULTS.csv，evaluation_results/fixed_extra.csv')
add('PROJECT_AUDIT','原论文给出的物理交互对照','原论文 Table III 中，同一 Approx@2mm 策略在近似抓取和真实接触模拟下分别达到 76.5% 和 34.2%。','Xu 等的 SurRoL 论文在 III-A 至 III-C 介绍了目标条件学习、Bullet 交互和十项任务。IV-A 的图 5 比较学习表现，图 7 说明按距离附着和接触抓取的差异。表 III 中按交互方式训练的策略在交互条件下达到 81.3%。这些数字用于提出问题。这里所有基线都来自重新运行。\n官方 main 分支的 NeedlePick 随机采样针位和目标。固定版使用本地 needle_pick_RL_2，随机版使用 needle_pick_org，后者 haptic=True 改变了建约束的前提。历史 LP1 至 LP6 和 LP7 组会归档中的 BC、HER、DDPG、T1、T2 和 M1 记录保留在独立历史表中。历史上不同工况的成功率不进入本次比值。','02_interface','毕业设计/paper/仿真平台SurRoL.pdf，Table III。github.com/med-air/SurRoL，reproducibility/*.diff，reproducibility/historical.csv')
add('EXPERIMENT_PROTOCOL','两端共享工况和成功判据','每个回合固定 50 步，每步 0.2 秒。两端采用相同的 5 mm 距离阈值。','我们先在源端记录针的释放位姿、机器人实际关节、末端姿态和目标。目标端读取释放位姿和目标，按相同标称位姿驱动机器人并独立静置。两端重置后的状态允许有误差，逐步轨迹保留误差。固定抓取使用代码内相同的针位与目标常数。\n到达以第 50 步工具尖端与目标距离小于 5 mm 为准。抓取还要求出现抓取约束、针标记曾提升超过 5 mm，最后五步均命中、保持约束、闭爪且有接触。每步命中奖励为 0，未命中为负 1。命中不提前结束。工况从种子 8610000、8620000、8630000 起按任务编号。前置负偏移留给开发及验证。固定布局各分区实际重复，不能视为独立留出。','01_framework','experiment_scripts/run.py，analysis/results.py，benchmark_cases/')
add('POLICY_INTEGRITY_REPORT','同一份权重如何驱动两台仿真器','三个 Actor 的所有线性层、均值、标准差和归一化截断值均与源检查点逐数组相等。','到达选用历史 71254 的第 5,000 步。固定抓取采用 72411 的第 20,000 步。随机抓取采用 73501 延长训练到第 30,000 步的 M0。选取历史冻结清单中已有的策略，不根据本轮留出成绩换模型。\n输入是观测拼接三维目标，到达共 10 维，抓取共 22 维。标准化后裁剪至正负 5，经过三个 256 单元 ReLU 隐层和五维 tanh 输出。两端使用同一 NumPy 推理函数，无噪声、无梯度更新、无示范或动作纠正。每对轨迹校验模型 SHA-256 和目标向量。','02_interface','reproducibility/audit.log，configs/R.json、F.json、P.json，EXPERIMENT_MANIFEST.csv')
add('ZERO_SHOT_TRANSFER_REPORT','到达策略在 200 个工况中保留 193 个','PyBullet 成功 200/200，Isaac Sim 成功 193/200。成功率下降 3.5 个百分点。','到达策略的 PRR 与原成功工况保留比例均为 96.5%。按配对工况有放回抽样 5,000 次，PRR 的 95% 区间为 94% 至 99%，差值区间为负 6 至负 1 个百分点。双侧精确 McNemar 检验 p=0.015625。\n7 个丢失工况都在第 6 至 8 步曾经命中，最终误差却在 5.13 至 6.21 mm 之间。如果只统计回合内任意一次命中，就会漏掉这类保持失败。所有失败编号和逐步误差都可在配对文件和原始轨迹中复核。','03_success','evaluation_results/lost.csv，EXPERIMENT_MANIFEST.csv，FINAL_RESULTS.csv')
add('reports/FIXED','固定抓取对机械臂初态敏感','固定针位下加入两步合法动作扰动后，PyBullet 完成 18/20，Isaac 完成 3/20。','固定主工况 F8620000 的首次配对是源端成功、目标端失败。目标端第 7 步已有双指接触，却没有建立约束。独立进程连续执行同一布局 20 次，两端均为 20/20。这些重复只代表一种几何布局。现有记录不足以确定跨批差异的来源。\n作为补充，两端用同一个四维均匀随机向量乘以 0.4、0.4、0.22、0.15，夹爪分量为 0.5，执行两次后重置回合计数。20 对中双成功 3、丢失 15、双失败 2，PRR 为 16.7%。这是独立扰动分布上的估计，不能替换固定单次。','04_retention','evaluation_results/fixed_extra.csv，FJ 为扰动，FD 为重复，raw_data/pre.log')
add('reports/RANDOM','随机抓取的成功率下降 24.5 个百分点','源策略从 114/200 降到 65/200。成功率之比为 57.0%，95% 配对区间为 46.1% 至 68.5%。','随机抓取的源端成功率为 57.0%，Wilson 95% 区间为 50.1% 至 63.7%。目标端为 32.5%，区间为 26.4% 至 39.3%。逐工况差值的配对 Bootstrap 区间为负 32 至负 17 个百分点。双侧精确 McNemar 检验 p=2.63×10⁻⁹，未做跨任务多重比较校正。\n54 个工况两端都成功，60 个只在源端成功，11 个只在目标端成功，75 个都失败。若问题是原先能完成的工况能否继续完成，分子只能用 54，除以源端的 114 得到 47.4%。新增的 11 个成功只能计入总体成功率之比。','11_pairs','evaluation_results/pairs.csv，FINAL_RESULTS.csv。Bootstrap 种子 142')
add('FAILURE_ANALYSIS','随机抓取的主要损失出现在建约束之前','60 个丢失工况中，全部接近了针，39 个出现双指接触，只有 8 个建立抓取约束。','按物理事件看，21 个工况未记录到双指同时接触，31 个有双指接触却未建立约束。在建约束的 8 个工况里，仍有失败发生在提升、持针到达和末段保持。接触检测只采样控制步边界，可能漏掉子步中的瞬态接触。\n另按 8 mm 接近、4 mm 且偏航误差不超过 15 度对齐、闭合指令、接触、约束、提升、持针到达和保持依次检查。60 个丢失工况首次缺项分别为 0、16、0、17、22、1、1、3。对齐是诊断指标，成功判据没有加入这个条件。图中的累计计数要求前面各项均曾满足，不代表严格时序。','10_stages','evaluation_results/stages.csv，lost.csv，EXPERIMENT_MANIFEST.csv')
add('ENVIRONMENT_EQUIVALENCE_REPORT','同一动作序列下，手术针轨迹仍会分离','随机抓取前 10 对开环重放中，末端位置 RMSE 平均为 0.83 mm，针标记为 28.43 mm。','我们在 Isaac 逐步回放源策略的 50 个动作，逐元素核对动作相等。每回合从初始帧到第 50 步计算三维欧氏距离的均方根，再对工况取均值。固定单次的末端偏差为 0.60 mm，但针标记偏差为 32.82 mm。到达前 10 对末端偏差均值为 9.74 mm，闭环仍可通过新观测纠正误差。\n抓取重置后针标记位置已经相差约 1.77 mm。开环差异包含初态、伺服和接触，不单独识别求解器。关节按名称映射，插入量换算为米，姿态误差取相对旋转角。','09_replay','evaluation_results/replay.csv，trajectories/*IX.json，*BA.json')
add('PHYSICS_DISCREPANCY_ANALYSIS','降低夹爪摩擦系数改变了固定抓取结果','开发工况 F8619996 在摩擦系数 0.5、0.4、0.5 下依次成功、失败、成功。','我们只改变夹爪静摩擦和动摩擦共用的材料系数，保持碰撞偏移、针和托盘材料、动作、模型和判据不变。每个条件重新创建环境，闭环策略前后各执行一次，中间重放源动作。闭环在每个系数下的两次结局一致。两个随机开发工况没有呈现相同翻转。\n这支持固定工况对夹爪材料敏感。它不能证明默认摩擦错误，也不能给 200 个随机布局的性能损失分配因果比例。Kit 对部分连杆给出近似惯量警告，Bullet 也记录了移除约束警告。两端依据环境维护的约束状态判断抓取，未逐帧独立枚举所有物理关节。','08_needle','evaluation_results/ablation.csv，experiment_scripts/friction.py，raw_data/ablation/。图示 P8630001 的闭环轨迹')
add('PERFORMANCE_RECOVERY_REPORT','监督适配恢复 11 个工况，同时丢失 2 个','在同一批 30 个随机布局中，M0 成功 12 次，M1 成功 21 次，净增 9 次。','历史 M1 从 M0 出发，利用 Isaac 示范做监督适配。历史开发记录选择了 100 次更新的版本，学习率为 0.0001。本次没有用新的测试数据更新参数。两个模型同成功 10 个、同失败 7 个。适配后成功率从 40% 升到 70%，仅适用于前 30 个配对工况。\n固定工况的历史 T1 也在本次复测通过一次，但同布局的冻结策略在其他批次本来就能成功，因此不能从这一对推断恢复幅度。Reach 未单独适配。没有把任何适配结果计入冻结 PRR。','15_recovery','evaluation_results/recovery.csv，Isaac-Surgical-Research/runs/lp5/phase1-training.json，scripts/lp2/train_t1.py')
add('CROSS_PLATFORM_TRAINING_REPORT','等预算训练只覆盖早期学习','每端每任务采用三个独立种子，每次 1,000 环境步、20 回合、48,000 个决策内物理步和 400 次更新。','两端使用同一 CPU DDPG+HER 学习器，前 500 步随机探索，随后每回合更新 40 次。future HER 的 k 为 4，回放容量 100,000，批量 128，折扣 0.99，软更新系数 0.005，两个学习率均为 0.001。抓取新训练不加示范，历史 DDPGBC 单列。到达、固定、随机依次使用 911 至 913、1911 至 1913、2911 至 2913，实际种子和预算以运行入口和日志为准。\n'+'\n'.join(train)+'\n曲线记录探索时的终点误差。预算不足以判断最终收敛和样本效率。各模型仅在结束时做无噪声测试，工况复用时不能把不同种子的测试次数合并为独立样本。','05_learning','training_logs/*/episodes.json，evaluation_results/train.csv，experiment_scripts/train*.py')
add('COMPUTATIONAL_EFFICIENCY_REPORT','单环境下，Isaac 的步进吞吐量较低','到达每秒约 34.2 对 22.8 步，随机抓取约 50.3 对 13.9 步，前者为 PyBullet。','机器搭载 i9-12900H、RTX 3060 Laptop 6 GiB，Windows 11 可见内存约 15.7 GiB。源端为 Ubuntu WSL、PyBullet 3.0.9，目标为 Windows 原生 Isaac Sim 5.1.0，CPU PhysX，GPU dynamics 关闭。两端无在线相机采集。每秒控制步以累计 50 步调用耗时计算，物理步率为该值乘 48。\n计时不含重置和策略推理。随机任务源端平均推理 0.18 ms，目标端 0.12 ms。源端记录进程最大 RSS，目标端记录重置后的 Kit 工作集。显存为整机采样，目标端训练还包含 WSL 通信。部分任务同时运行，这些数字描述本次执行，不能外推到隔离机器或 GPU 并行模式。','13_speed','reproducibility/system.txt，evaluation_results/groups.csv，training_logs/I*/resources.csv')
add('reports/LIMITS','接触事件决定了后续验证的重点','同一网络在到达任务中保留了大部分表现。随机抓取需要优先核查双指接触和约束建立。','本研究确认了三种任务设置的状态接口和策略推理能在两个平台执行。由于工况重置存在残差、伺服不同、固定和随机任务还改变了偏航增益和约束规则，不能把任务间差距单独解释为随机化的影响。\n后续最有信息量的测试是从相同的沉降后状态出发逐子步记录双指接触和法向力，并在隔离进程内复验约束时序。跨平台测试能暴露控制策略对接触的依赖。当前证据没有覆盖全部 SurRoL 任务，也没有验证真实机器人性能。','07_eef','evaluation_results/lost.csv，replay.csv。图示 P8630001')
P('reports/content.json').write_text(json.dumps(items,ensure_ascii=False),encoding='utf8')
write('presentation/逐页讲述稿','\n\n'.join(f"## {i+1}　{x['title']}\n\n{x['lead']}\n\n{x['body']}" for i,x in enumerate(items)))

import re
for i,x in enumerate(items):
 sentences=x['body'].replace('\n','').split('。')
 if i==11:sentences=[sentences[0],'到达任务中，PyBullet 三个种子在复测时均未命中，Isaac 只有一个种子成功三次','抓取任务两端都未完成一次完整抓取','这些结果说明训练还处于早期，不能比较最终上限']
 x['cue']='。'.join(sentences[:3])+'。'
P('reports/content.json').write_text(json.dumps(items,ensure_ascii=False),encoding='utf8')
write('presentation/逐页讲述稿','\n\n'.join(f"## {i+1}　{x['title']}\n\n{x['lead']}\n\n{x['cue']}" for i,x in enumerate(items)))
