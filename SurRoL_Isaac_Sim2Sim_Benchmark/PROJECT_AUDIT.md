# 原论文给出的物理交互对照

原论文 Table III 中，同一 Approx@2mm 策略在近似抓取和真实接触模拟下分别达到 76.5% 和 34.2%。

Xu 等的 SurRoL 论文在 III-A 至 III-C 介绍了目标条件学习、Bullet 交互和十项任务。IV-A 的图 5 比较学习表现，图 7 说明按距离附着和接触抓取的差异。表 III 中按交互方式训练的策略在交互条件下达到 81.3%。这些数字用于提出问题。这里所有基线都来自重新运行。
官方 main 分支的 NeedlePick 随机采样针位和目标。固定版使用本地 needle_pick_RL_2，随机版使用 needle_pick_org，后者 haptic=True 改变了建约束的前提。历史 LP1 至 LP6 和 LP7 组会归档中的 BC、HER、DDPG、T1、T2 和 M1 记录保留在独立历史表中。历史上不同工况的成功率不进入本次比值。

证据见 毕业设计/paper/仿真平台SurRoL.pdf，Table III。github.com/med-air/SurRoL，reproducibility/*.diff，reproducibility/historical.csv

## 历史清单校验

本轮复核 LP6 冻结清单的 1,447 项，1,445 项字节一致，缺失 0 项。SURROL_MODULE_AUDIT.md 与 TASK_EQUIVALENCE_PROTOCOL.md 的相对链接随此前目录整理发生变化；仅在内存中将 ../毕业设计/ 换回 ../ 后，两文件均恢复历史 SHA-256。历史策略、训练日志和数据未据此重新分类为本轮结果。详见 reproducibility/history_check.csv。另保留 LP7 清单、历史结果、原始任务源码差异与当前输入指纹。
