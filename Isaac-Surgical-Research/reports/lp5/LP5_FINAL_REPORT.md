# LP5 随机抓针监督适配

基线 M0 在原 Isaac 开发结果为 13/30，对应源 Bullet 14/30。双成功 9、Bullet 独成 5、Isaac 独成 4、双失败 12。

| 策略 | 原生开发完整成功 |
| --- | --- |
| Random | 0/30 |
| Oracle | 29/30 |
| M0 | 13/30 |
| M1 | 20/30 |
| LP4_bc_continuous | 0/30 |
| LP4_bc_classifier | 0/30 |

监督历史策略工程门为 未通过或未完成。各模型实际完成的比较与正式评估情况在验收中单独记录。

[验收](../../reports/lp5/STAGE_LP5_ACCEPTANCE.md)、[保持与恢复](../../reports/lp5/LP5_POLICY_RETENTION.md)、[跨引擎首次分歧](../../reports/lp5/LP5_FIRST_DIVERGENCE.md)、[闭环机制](../../reports/lp5/LP5_BC_FAILURE_DIAGNOSIS.md)、[独立评价](../../reports/lp5/LP5_SEALED_EVALUATION.md)、[资源](../../reports/lp5/LP5_RESOURCE_BENCHMARK.md)
