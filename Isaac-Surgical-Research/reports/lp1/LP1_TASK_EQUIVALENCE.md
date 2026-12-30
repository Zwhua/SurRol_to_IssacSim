# 固定布局 NeedlePick 契约

真实 Windows CPU PhysX，240 Hz，48 个子步每动作，50 控制步后 Gymnasium 截断。观测 19 维，拼接目标后 Actor 输入 22 维。顺序为 EEF XYZ、EEF Euler、夹爪角、针 COM XYZ、针 COM 相对 EEF、marker XYZ、marker Euler。目标及位置特征按 SCALING=5 转换。针 marker 和 COM 来自不同局部偏移。

动作 5 维，裁剪至 [−1,1]。XYZ 增量最大 10 mm/轴/步，yaw 最大 π/6，负夹爪动作关闭，其他动作打开至原版 40° 总张角。固定目标 (0.55, 0, 0.7152) m，时间和奖励采用源设置。4.98/5.00/5.02 mm 的奖励分别为 0/−1/−1。完整成功要求末五步每步均成功、闭爪命令、约束存在且至少一指接触。完整门和位置奖励分别记录。

本地伺服在每个控制步内更新四次驱动目标，补偿静态跟踪误差。针沉降保持 60 步。接触采用非零冲量的 PhysX 当前帧报告。实验覆盖接口与固定布局行为，跨引擎逐帧等效和力标定仍待测。

[实现](../../scripts/lp1/needle_pick.py) · [裁剪和重置回归](../../runs/lp1/pick-contract-01/contract.json) · [逐步观测和终点](../../runs/lp1/pick-dev-01/steps.jsonl)
