# LP4 原任务、物理和评价源码审计

3B 的本地注册入口将 NeedlePickOrg3B-v0 映射到 surrol.tasks.needle_pick_org:NeedlePick，50 步 TimeLimit。继承 PsmEnv 和 SurRoL 默认 0.2 s 控制周期。固定版走 needle_pick_RL_2，采用不同的 yaw 和接触生命周期。

Org3B 源文件的 WORKSPACE_LIMITS 注释范围与实际运行控制不同。PsmEnv 读取 WORKSPACE_LIMITS1，额外加 10.2 mm EEF/TIP 偏置。针原点随机采样依次读取 yaw、x、y 三个 np.random.rand，60 个物理子步沉降后取两个 np.random.randn 生成目标 XY。源码没有无效布局的拒绝采样。Goal 的 XY 高斯分布未经裁剪。

源开发 Oracle 30/30，Random 0/30。源 3D 封存 Oracle 100/100、DDPGBC 30k 50/100，封存布局只用作历史背景。迁移前登记 27/30 Oracle 门，相同源开发布局上要求 Random 完整成功为零。

[I0 契约](../../TASK_EQUIVALENCE_PROTOCOL.md)、[I0 模块审计](../../SURROL_MODULE_AUDIT.md)、[I0 映射](../../MIGRATION_MAPPING.csv)、[固定版与 Org3B 差异](../../reports/lp4/LP4_FIXED_ORG_DIFFERENCES.csv)
