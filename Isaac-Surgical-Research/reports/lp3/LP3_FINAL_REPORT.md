# LP3 Isaac NeedlePick Critic 校准及策略退化

冻结历史 72411 的原生复验完整成功 20/20。T2 原版短跑完成 250 个环境步与 100 次 Actor 更新。终态 T2 指标为 0/3。

最小的分组验证 MC MAE 来自 V2 的第 100 步，为 8.509，随机 V0 为 21.835。有效动作配对 3 对，涉及 1 个独立布局组。Critic 门状态为 **BLOCKED**，Actor 放行标志为 **False**。本轮没有证据表明原版 RL 更新保持了 72411 的抓取能力，保护性方法按门控未执行。

在原版 T2 的真实示范训练批次中，RL/BC 梯度余弦为负 46/50。报告分别保留原版训练、固定 Critic 的 Actor 目标分解及真实单步反事实。Q-filter 是否压制高价值的专家动作由配对真实回报判定，阶段覆盖、ties 和物理恢复误差留在原始记录。

## 验收和复核

- [完整验收表](../../reports/lp3/STAGE_LP3_ACCEPTANCE.md)
- [T2 早期闭环与动作](../../reports/lp3/LP3_EARLY_COLLAPSE_ANALYSIS.md)
- [Critic 数值校准](../../reports/lp3/LP3_CRITIC_CALIBRATION.md)
- [真实排序与门控](../../reports/lp3/LP3_VALUE_RANKING.md)
- [U0–U3 分解](../../reports/lp3/LP3_UPDATE_DECOMPOSITION.md)
- [闭环指标](../../reports/lp3/LP3_POLICY_COMPARISON.md)
- [内存与时间](../../reports/lp3/LP3_RESOURCE_BENCHMARK.md)
- [冻结核验](../../reports/lp3/LP3_BASELINE_FREEZE.md)
