# 验收与证据索引

主结论 PARTIAL。下表各格为完整成功次数 / 评价回合数。R、F、P 是各自的留出主工况，控制和适配用其前缀。所有序列完整运行 50 步。

|编号|对象|到达|固定|随机|状态与文件|
|---|---|---:|---:|---:|---|
|E01|Bullet Oracle|10/10|1/1|10/10|COMPLETE，groups.csv BO|
|E02|Isaac Oracle|10/10|1/1|9/10|COMPLETE，IO|
|E03|Bullet 随机|0/10|0/1|0/10|COMPLETE，BU|
|E04|Isaac 随机|0/10|0/1|0/10|COMPLETE，IU|
|E05|源策略原测|200/200|1/1|114/200|COMPLETE，BA|
|E06|直接迁移|193/200|0/1|65/200|COMPLETE，IA。固定敏感性另见 fixed_extra.csv|
|E07|历史目标原生|10/10|0/1|0/10|COMPLETE，IN。训练预算不同|
|E08|历史目标模型回源|10/10|0/1|0/10|COMPLETE，BN|
|E09|历史监督适配|NOT RUN|1/1|21/30|PARTIAL，IM。复测已有 T1、M1。未新增微调|
|E10|同动作重放对数|10|1|10|PARTIAL，IX，replay.csv。重放源 Actor 全回合，未做独立分段激励|

N 的 R 为 Reach 5000 DDPG+HER，F 为 LP2 DDPGBC scratch，P 为 LP4 HER 1000。新同预算训练另见 train.csv。所有小样本控制仅检查环境和策略是否可执行。冻结策略、历史目标模型和重训模型各自独立。

|验收问题|状态|证据与边界|
|---|---|---|
|任务与接口|PARTIAL|ENVIRONMENT_MAPPING.md。仅针到达和两种抓针设置。沉降后初态和伺服未严格一致|
|性能损失与配对|COMPLETE|FINAL_RESULTS.csv，evaluation_results/pairs.csv、lost.csv。固定仅 1 种几何初态|
|失败位置|PARTIAL|stages.csv，事件按控制步末采样，首个诊断缺项不等同于物理根因|
|单因素消融|PARTIAL|ablation.csv，27 次开发回合，3 个几何工况。未对测试集调参|
|训练|PARTIAL|train.csv，18 次千步训练。短预算、无示范，无法得到完整学习曲线或收敛步数。长预算及多种子带示范重训 NOT RUN|
|效率|PARTIAL|groups.csv，training_logs/I*/resources.csv。不同 OS，存在并发负载。专属显存及并行 GPU 测速 NOT RUN|
|恢复|PARTIAL|recovery.csv。适配子集不可与全量分母直接比较。仅校准带来的正式增益 NOT RUN|
|视频|COMPLETE|videos/ 及 reproducibility/validation.log。共享 URDF 离线渲染，无原生 RTX 录屏|
|外推|NOT RUN|未测试扩展任务或真机，不能作 Sim-to-Real 结论|

原始训练失败记录保留于 training_logs/failed*。首次源训练的布尔量序列化失败，显式转换为 Python 原生类型后从头重跑。首次 Windows 训练的 UNC 路径转换失败，改成明确的 WSL 工程路径后重跑。Kit 日志见 raw_data/kit*.log。正式推理未通过更换模型消除失败。配对清单随执行生成，采用独立种子和只读历史策略，未使用外部盲测托管。
