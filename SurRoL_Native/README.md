# SurRoL 原生训练迁移

正式对照已结束。优先阅读 [结果报告](RESULTS.md) 和 [单机说明](使用说明.md)。下列命令供复现实验使用。

本目录独立于上一轮 SurRoL_RL_Transfer。Windows 目录保存 Isaac 运行时、任务资产、单进程训练结果与日志。Ubuntu 项目根下的 SurRoL_Native/runs 保存统一对照的原始轨迹、损失、检查点和 HER 记录。

## 独立 Isaac 运行
PowerShell 进入当前 Windows 目录，使用本机 F:/W2Isaac/sim。demos.ps1 从真实 Isaac 交互生成随机和固定抓针示范，运行将写回 demo/I。纱布用 ./collect.ps1 -RunArgs @('gauze','811001')。已有的示范可直接用于下列命令，不必重复采集。

    ./standalone.ps1 -RunArgs @('--quick','--tasks','random')
    ./standalone.ps1 -RunArgs @('--tasks','fixed','--seed','72411')
    ./standalone.ps1 -RunArgs @('--quick','--tasks','random','--agent','bc')

该入口直接用 Isaac 自带 Python、PyTorch 和 PhysX，在同一进程运行，禁用 pybullet 导入。输出保存在 standalone 的带时间戳子目录。quick 为两回合联通测试，跳过预热，不用于效果对比。默认正式为 20,000 步。训练器由 framework/port.py 根据项目原 RLTrainer 生成，采用本地日志、单进程、无渲染和独立评估种子，保留上游代理工厂、采样器、双池与检查点逻辑。仅把本地生成的可信示范转成原版 init_buffer 所需格式。脚本不上传数据。

## 可复核的双端对照
两端各运行一份 WSL CPU 学习器 train.py，使用相同的原版 rl 模块。I 端只与 Windows Isaac 通信，禁用 pybullet 与 surrol 环境包导入。B 端单独启动原项目 Gym 任务。每端仅从自己的 demo 子目录读取示范，初始化两池并用示范更新一次归一化。到达任务保持无示范。使用独立噪声和布局随机流。实验前将 Windows 的 demo/I 目录原样同步至 WSL demo/I。B 侧用原 WSL SurRoL Python 分别运行 bullet_env.py random 与 bullet_env.py fixed。运行 preflight.py 前须完成试跑。仅在确认没有同一组在运行后才使用正式命令。

    ./isaac.ps1 -RunArgs @('--smoke')
    ./bullet.ps1 -Smoke
    ./isaac.ps1
    ./bullet.ps1

每个正式入口依次执行随机抓针、固定抓针、到达。中断后重启通过逐回合重放恢复参数和经验池并核对散列。日志中可能出现 Bullet 警告与下一行粘连，正式计数以 npz 和 JSON 为准。WSL 原项目环境执行 audit_native.py --smoke 复核试跑，audit_native.py 可在训练中只查存档，audit_native.py --final 检查全部完成。最终验收不得只看 done.json。

## 覆盖边界
registry.json 来自本地上游注册文件，记录了 24 个注册项及其源文件情况，不等同于已经通过验证的 Isaac 环境。保留与原项目一致的状态训练任务和资源配置，尚未验证的项目见工作记录。

