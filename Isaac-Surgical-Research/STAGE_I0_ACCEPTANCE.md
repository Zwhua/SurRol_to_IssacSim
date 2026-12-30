# 阶段 I0 验收

**2026 年 11 月 28 日。技术预研与方案交付完成。远程硬件实测和 Isaac 运行验收待 I1。** 本阶段不安装 Isaac，不执行任务迁移，不运行历史策略，不开始强化学习训练。

| 验收项 | 状态 | 核查说明 |
|---|---|---|
| Sim/Lab 版本 | 已明确 | 主线选择官方 Sim 6.2.0 / Lab v3.0.0 / Python 3.12 / PhysX。i4h 发布版与 HEAD、ORBIT 历史分支各有独立依赖记录。[版本](ISAAC_VERSION_COMPATIBILITY.md) |
| 当前机器 | 已测不满足 I1 主机条件 | RTX 3060 Laptop 6 GiB 与 WSL 7.6 GiB RAM。常规 WSL 的 CUDA 可见，但 Vulkan 设备枚举失败，Docker daemon 不可用；未启动 Isaac。[环境](HARDWARE_ENVIRONMENT_AUDIT.md) |
| 远程机器 | 待验证 | 未取得可访问的服务器入口。报告给出原生 Linux、RTX、内存、Vulkan、容器及网络的只读检查清单。 |
| ORBIT-Surgical 与 i4h | 已完成源码可行性审阅 | 核对固定提交、两套 i4h 版本及五个工作流源码。ORBIT PSM USD 已核对 USDC 文件头、Git blob、长度和 SHA-256，未执行 USD 场景加载；医疗 CDN 三个对象 HEAD 可达，子资源闭包待验证。[比较](RELATED_PROJECTS_COMPARISON.md) · [源码索引](evidence/upstream_sources.json) |
| SurRoL 原资产及模块 | 已完成静态审计 | 13 份 URDF、150 条几何、110 条关节、121 条惯性记录；27 条模块迁移映射，覆盖三核心任务、物理机制、算法、旧模型、示范和评估。[模块](SURROL_MODULE_AUDIT.md) · [映射](MIGRATION_MAPPING.csv) |
| 迁移决策与风险 | 已形成 | 方案 C 为主线，通过 A 的 PSM USD 做 I1 冒烟，B 保留参考；关键风险为坐标缩放、RCM、针碰撞、约束生命周期与跨引擎策略偏差。[风险](RISK_REGISTER.md) |
| 一致性和旧策略 | 已设计 | 5 mm 原阈值及 50 步规格保留；源观测和 Normalizer 测试与动态误差区分，I0 未运行相应实验。[协议](TASK_EQUIVALENCE_PROTOCOL.md) |
| I1 与 I1–I10 | 已制定 | I1 先核验运行环境及已有 PSM 场景，之后依次为运动学与控制、NeedleReach、两种 NeedlePick。旧策略、训练及并行放在后续。[路线](MIGRATION_ROADMAP.md) |

工作区变更仅落在本目录。对预研开始前记录的 8472 个受保护文件，结束时复查路径、长度和修改时间；论文主 PDF、6D 回退与阶段四关键材料另行核对 SHA-256。保护清单详细口径及结果见 [I0 校验记录](evidence/verification.txt)。下载的上游文本与 USD 保存在独立临时区，交付仅保留固定提交、源文件索引及校验值。历史文件与解释器环境保持原样。
