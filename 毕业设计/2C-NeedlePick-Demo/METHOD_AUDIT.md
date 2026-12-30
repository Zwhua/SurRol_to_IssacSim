# 仓库示范辅助方法审计

仓库 rl/README.md 指定 NeedlePickRL-v0 可通过 DDPGBC 与 demo_path 训练。通用 train.yaml 默认 200 条示范、100,000,001 环境步，默认 NeedlePick-v0 和机器专用路径。数据采集程序默认生成 200 条，保存 obs、acs、info；原筛选使用任一步原生成功。本轮固定布局限制示范多样性，故采用 30 条并另核查真实约束、抬升及完整保持。仍输出仓库 init_buffer 需要的字典序列和动作数组，另存不依赖 pickle 的数值镜像、真实奖励及物理轨迹。

DDPGBC 默认 future HER（k=4，0.8）、批量 128、每回合 40 周期、随机预热 1,000 步。RLTrainer 对混合训练池和独立示范池都调用仓库 init_buffer，只有后者初始化归一化。随后在线轨迹只加入混合池，并做原有 HER 归一化。每周期顺序为混合池 Critic、混合池 Actor、示范池 Critic、示范池 Actor、软更新目标网络。按调用各池每批 128，混合池抽到的部分样本也是预填示范，实际数据来源比例需另计。

混合 Actor 损失为 −Q 加动作平方正则。示范 Actor 在此基础上加权重为 5 的动作均方误差，只对目标 Critic 认为示范动作价值不低于当前动作的样本启用。仓库 DDPGBC 没有独立 BC 预训练。两条 Actor 分支均保留原强化学习 Q 目标。BC-only 使用仓库 BC.update 和 BC.update_actor，只最小化示范动作均方误差，无 Critic 或 RL Actor 更新。本轮使用两个独立初始化、相同种子和示范，BC 不收集在线训练交互。

复用仓库 DDPGBC／BC 类、Actor、Critic、更新顺序、示范加载、HER 和归一化。阶段代码封装局部单进程入口、阶段采样、损失监视和匹配评价。监视器从实际前向输出复算原损失，并对部分混合池 Actor 步单独量测 −Q 对 Actor 权重的梯度及实际权重变化。仅调整诊断预算及路径。

本地 NeedlePickRL-v0 是 19/3/5 维、固定布局的单臂环境。注册的 NeedlePick-v0 指向 needle_pick:NeedlePick，但任务文件源码只有 NeedlePickFullDof，基类还依赖 dvrk、rospy 和 PyKDL。原标准入口已实测 gym.make，当前 Conda 环境在导入 dvrk 时失败。FullDof 源码的针位置、偏航和目标含随机采样，不能视为当前任务。保留环境和注册源码，不替换类名或配置实机依赖。当前实验评价的是本地固定布局与仓库算法的结合。 [标准入口实际检查](evaluation/standard_needlepick.json)
