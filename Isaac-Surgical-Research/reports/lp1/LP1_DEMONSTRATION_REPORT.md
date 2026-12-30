# Isaac Oracle 示范

30/30 完整成功，1500 条 transition。单一固定布局。动作序列与 achieved goal 轨迹在小数 5 位签名下分别有 2 和 2 条不同的记录。

逐回合和逐步 JSONL 保存全部回合，包括动作后状态、奖励、终止/截断、末步观测、接触和约束。第 0 步保存 reset 初态，第 1 至 50 步记录对应动作和动作后状态。BC 收集器按逐回合键建立回放，用原 AuditedSampler 验证同回合 future 重标。

[示范清单](../../runs/lp1/pick-demo-01/demo_manifest.json) · [示范原始轨迹](../../runs/lp1/pick-demo-01/steps.jsonl) · [显式 transition](../../runs/lp1/pick-demo-01/success_transitions.jsonl.gz)
