# LP4 任务契约与 HER

19 维观测由 EEF 位姿及夹爪、针 COM、相对位置、marker 和 marker 欧拉角组成。Obs 19 + 目标 3 用于 Actor。原始作用量为 XYZ、yaw、夹爪符号五维。距离严格小于 5 mm 时奖励 0，否则 −1。50 步截断，提供 terminal observation。

源 HER future 采样在 5 条真实轨迹中核验了 128 项，97 项被重标。每个 future 均在本回合，奖励按新目标重算。

[实际 HER 审计及重算样本](../../runs/lp4/her-contract.json)
