# NeedleReach 契约

7 维 observation、3 维 achieved goal 和 desired goal、5 维 action。Isaac 场景以米为单位，历史策略接口中的位置乘 5。末端平移最多 10 mm/轴/步，yaw 输入及夹爪输入依原 Reach 的锁定逻辑处理。针使用原始凸分解，设计目标为沉降后 waypoint_1 加 5 mm。达到目标后仍运行到 50 步截断。

4.98、5.00、5.02 mm 奖励分别为 0、−1、−1。相同种子及裁剪等价命令的最大观测差为 8.91×10⁻⁷。已检查空间、截断、终点观测和有限值。Oracle 门为开发种子 520001–520010 中至少 9 个回合末步成功，按历史 27/30 比例设定。

| 策略 | Ever | Final | Hold5 | 平均最后距离 |
|---|---:|---:|---:|---:|
| Random | 0/10 | 0/10 | 0/10 | 60.95 mm |
| Oracle | 10/10 | 10/10 | 10/10 | 1.95 mm |

PhysX 的接触与惯量计算、Gymnasium 的种子流和差分 IK 是本地实现差异。历史 PyBullet 逐步轨迹与初始状态分布尚待跨引擎对照。

[契约测试](../../runs/local/reach-contract-01/contract.json) · [回合结果](../../runs/local/reach-dev-02/episodes.json) · [Oracle 轨迹](../../runs/local/reach-dev-02/oracle_trace.csv) · [随机轨迹](../../runs/local/reach-dev-02/random_trace.csv)


接触摩擦和碰撞求解采用本地 PhysX 默认材质路径。Bullet 源场景的显式摩擦系数与 SI 场景的动力学缩放还需要逐项对照。
