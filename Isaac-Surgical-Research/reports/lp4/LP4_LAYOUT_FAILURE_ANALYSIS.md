# LP4 按布局与阶段的失败

| 策略 | yaw 类别 | 回合 | 完整 | 首个缺失阶段计数 |
| --- | --- | --- | --- | --- |
| oracle | central | 14 | 13 | no_constraint=1 |
| oracle | negative-outer | 8 | 8 | — |
| oracle | positive-outer | 8 | 8 | — |
| random | central | 14 | 0 | no_approach=14 |
| random | negative-outer | 8 | 0 | no_approach=8 |
| random | positive-outer | 8 | 0 | no_approach=8 |
| oracle_repeat | central | 3 | 3 | — |
| oracle_repeat | negative-outer | 2 | 2 | — |
| historical_trained | central | 14 | 6 | no_bilateral_contact=6, hold_failed=1, no_constraint=1 |
| historical_trained | negative-outer | 8 | 3 | hold_failed=1, no_bilateral_contact=3, no_constraint=1 |
| historical_trained | positive-outer | 8 | 4 | no_approach=3, no_constraint=1 |
| fixed_T0 | central | 3 | 0 | no_approach=3 |
| fixed_T0 | negative-outer | 2 | 0 | no_approach=2 |
| fixed_T1 | central | 3 | 0 | no_approach=2, no_bilateral_contact=1 |
| fixed_T1 | negative-outer | 2 | 0 | no_approach=2 |
| fixed_C4-hold | central | 3 | 0 | no_lift=1, no_approach=2 |
| fixed_C4-hold | negative-outer | 2 | 0 | no_approach=2 |
| bc_continuous | central | 14 | 0 | no_bilateral_contact=14 |
| bc_continuous | negative-outer | 8 | 0 | no_bilateral_contact=8 |
| bc_continuous | positive-outer | 8 | 0 | no_bilateral_contact=8 |
| bc_classifier | central | 14 | 0 | no_bilateral_contact=6, no_approach=8 |
| bc_classifier | negative-outer | 8 | 0 | no_bilateral_contact=4, no_approach=4 |
| bc_classifier | positive-outer | 8 | 0 | no_approach=8 |
| ddpg_her | central | 3 | 0 | no_approach=3 |
| ddpg_her | negative-outer | 2 | 0 | no_approach=2 |
| bc_corrected | central | 14 | 0 | no_bilateral_contact=13, no_lift=1 |
| bc_corrected | negative-outer | 8 | 0 | no_bilateral_contact=7, no_constraint=1 |
| bc_corrected | positive-outer | 8 | 0 | no_bilateral_contact=8 |

720012 在闭爪开始时检测到双指并激活。控制步末未保留双指同针，未创建约束。初始接近和对准均通过。其他失败按各布局原始事件核对。

首个缺失阶段用于定位现象。不同控制器、接触与约束参数共同影响结果。

[类别和失败计数](../../runs/lp4/comparison.json)、[单布局原始状态对照](../../runs/lp4/extended-evidence.json)
