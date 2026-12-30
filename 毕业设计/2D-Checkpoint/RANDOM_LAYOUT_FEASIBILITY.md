# 随机布局变体可行性

项目的 Gym 注册入口 NeedlePickRL-v0 使用 `needle_pick_RL_2:NeedlePickRL`，针 XY、偏航与目标均固定。另一个源码入口 `needle_pick_RL:NeedlePickRL` 继承同一 `psm_env_RL_2.PsmEnv`，在 Gym 未注册。本轮仅在探针进程中临时添加一个 50 步别名，直接加载源码。标准 NeedlePick-v0 使用 `needle_pick:NeedlePick`，经 `psm_env_full.py` 导入 dvrk 等组件。当前 Conda 环境实测标准入口报 `No module named 'dvrk'`，可启动的随机化变体无需该依赖。

随机变体把针 XY 分别在工作区中心附近均匀扰动 ±0.05 个仿真长度单位，对应实际任务中的 ±10 mm（SCALING=5）。针初始偏航为均匀采样 −90° 至 +90°。目标 XY 为工作区中心叠加标准差 10 mm 的独立高斯扰动，目标 Z 固定为上界下方 40 mm。随机性来自全局 NumPy，探针同时控制 NumPy 与 Gym 种子。8 个种子得到 8 个实际不同布局，重复首个种子的状态与轨迹完全一致。

Oracle 依据实际针位姿和目标重建四个航点。50 步试跑中，接近 8/8、进入几何对准区 8/8、真实抓取 0/8、完整保持 0/8。8/8 轮全程没有闭爪命令，探针与现有 Oracle 组合尚不能直接生成多布局成功示范。几何对准参考区与 Oracle 切换航点阈值各自独立。另一个差异是随机变体的 `_meet_contact_constraint_requirement()` 直接返回 True，固定任务使用抬升门槛。两者抓取条件应各自报告。

19 维观测、3 维目标、5 维动作和原有逐步／批量奖励接口已实测。现有 DDPG Actor 能生成合法维度的动作，HER 批量奖励与距离计算一致。DDPGBC 框架具备复用所需的接口基础，固定布局示范的跨布局有效性和训练效果尚无实验证据。此次仅运行少量原有脚本和接口探针。

[随机变体源码](../SurRoL_code/Benchmark/state_based/surrol/tasks/needle_pick_RL.py) · [注册入口](../SurRoL_code/Benchmark/state_based/surrol/gym/__init__.py) · [探针逐步数据](evaluation/random_layout_probe.json)
