# SurRoL 到 Isaac Sim 的手术机器人强化学习

这里记录了三个问题的实验过程。PyBullet 训练的策略能否直接迁移到 Isaac Sim？共用一套示范时，重新训练的效果有何不同？两个平台分别采集示范后，能否独立学会抓针？

**直接使用**　[下载 Isaac 单机包](SurRoL_Native/IsaacNative.zip) · [运行说明](SurRoL_Native/使用说明.md) · [完整实验报告](SurRoL_Native/RESULTS.md) · [目录详解](项目导航/目录说明.md) · [文件范围](项目导航/发布范围.md)

## 最新实验

两端各用自己的物理环境、目标和示范。每个任务每端训练三个种子，每个模型 20,000 步，使用末次模型。到达看末步 5 mm，完整抓针还要求提升超过 5 mm 并在最后五步维持目标、闭爪、约束和接触。

|任务|PyBullet|Isaac Sim|如何理解|
|---|---:|---:|---|
|到达|100%|100%|每个模型测试 100 个目标，不能据此认定轨迹等效|
|固定抓针|100%|83.33%|同一布局重复测试，不能推断泛化能力|
|随机抓针|36.33%|30.00%|每个模型测试相同的 100 个布局，训练种子间波动较大|

![训练回报和验证成功率](SurRoL_Native/results/overview.png)

[逐种子数据](SurRoL_Native/results/seeds.csv) · [全部回合](SurRoL_Native/verified.csv) · [九对模型复核](SurRoL_Native/audit_final.log)

单独的 Windows 随机抓针复现实验得到 46/100，详见 [单机复核](SurRoL_Native/results/windows_full.txt)。这是单种子补充实验。纱布与移环只做联通检查。没有覆盖上游全部任务，也没有实机验证。

## 第一次运行

解压单机包，在 Windows PowerShell 进入解压出的 IsaacNative 目录。已验证环境为 Isaac Sim 5.1 自带 Python 和 CPU PhysX。默认安装目录为 `F:/W2Isaac/sim`，路径不同时请修改启动脚本的 `$kit`。不需要启动 PyBullet 或 WSL。

```powershell
./standalone.ps1 -RunArgs @('--quick','--tasks','random')
```

先检查新建的 standalone 子目录里是否有 done.json、evaluation.json 和 model。短测只运行 100 步。需要从零训练时再执行下列命令。

```powershell
./standalone.ps1 -RunArgs @('--tasks','random','--seed','73501')
```

原生示范随包提供。重新采集会覆盖解压副本中的示范，请在独立副本运行 demos.ps1。双平台对照的 WSL 学习器依赖原项目目录结构，配置方法见 [双端复现](SurRoL_Native/README.md)。

## 按实验阶段查找

|阶段|阅读入口|
|---|---|
|01 · PyBullet|[毕业设计](毕业设计/) · [到达](毕业设计/1B-Final/README.md) · [固定抓针](毕业设计/2-Final/README.md) · [随机抓针](毕业设计/3B-RandomLayout-DDPGBC/README.md)|
|02 · Isaac 预研|[迁移路线](Isaac-Surgical-Research/MIGRATION_ROADMAP.md) · [物理与环境核验](Isaac-Surgical-Research/TASK_EQUIVALENCE_PROTOCOL.md)|
|03 · 冻结策略评测|[Sim2Sim 基准](SurRoL_Isaac_Sim2Sim_Benchmark/README.md)，评估已有策略的跨平台表现|
|04 · 共用示范重训|[第一轮对比](SurRoL_RL_Transfer/RESULTS.md)，两端使用相同的 Bullet 抓针示范|
|05 · 原生示范重训|[第二轮对比](SurRoL_Native/RESULTS.md)，两端独立采样、训练、评估|

两轮实验还调整了探索随机流和重置方式，跨轮变化不能只归因于示范来源。早期报告中的平台版本、项目状态和绝对路径仅对应当时的运行环境。

## 来源和使用边界

本项目基于 [Med-AIR/SurRoL 的 SR-VPPV 分支](https://github.com/med-air/SurRoL/tree/SR-VPPV)。保留 [上游 MIT 许可](毕业设计/SurRoL_code/LICENSE) 和 [上游项目说明](毕业设计/SurRoL_code/上游项目说明.md)。上游许可不自动覆盖其他第三方资产和新增研究材料。仅供仿真研究。
