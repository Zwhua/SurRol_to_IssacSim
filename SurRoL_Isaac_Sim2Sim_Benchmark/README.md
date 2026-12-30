# SurRoL 与 Isaac Sim 的跨平台策略评估

**PARTIAL，2026 年 12 月 14 日。** 三个任务设置的 E05、E06 已配对实测。结果仅适用于本项目的任务、策略和平台版本。

|冻结策略|Bullet|Isaac|PRR|变化（百分点）|原成功中保留|
|---|---:|---:|---:|---:|---:|
|到达 71254|200/200|193/200|96.5%|−3.5|193/200|
|固定 72411 主工况|1/1|0/1|0%|−100|0/1|
|固定同布局连续重复|20/20|20/20|100%|0|20/20|
|固定附加初态扰动|18/20|3/20|16.7%|−75|3/18|
|随机 73501|114/200|65/200|57.0%|−24.5|54/114|

固定主工况与重复是同一布局。两个运行批次的结局不同，不能把任一比率当作固定布局总体能力。随机抓取的原成功中有 60 个丢失，其中 52 个未建抓取约束。Isaac 单独完成 11 个。适配版本另测前 30 对，12/30 升至 21/30。

## 阅读顺序

- [中文技术报告](FINAL_TECHNICAL_REPORT.pdf) 和 [研究报告 Word](FINAL_RESEARCH_REPORT.docx)
- [成果工作簿](FINAL_RESULTS.xlsx)、[主表](FINAL_RESULTS.csv)、[固定补充](evaluation_results/fixed_extra.csv)、[丢失工况](evaluation_results/lost.csv)
- [组会汇报](presentation/跨仿真平台策略迁移.pptx) 和 [约十分钟讲述稿](presentation/逐页讲述稿.docx)
- [视频](videos/) 为真实逐帧状态的统一离线渲染。R、F、P 依次代表到达、固定、随机。1 为双成功，0 为源成功而目标失败。recovery 比较两个 Isaac 模型。
- [实验状态](EXPERIMENT_STATUS.md)、[环境映射](ENVIRONMENT_MAPPING.md)、[复现说明](REPRODUCIBILITY_GUIDE.md) 和 [评估记录](EXPERIMENT_MANIFEST.csv)

工作簿中的 R、F、P 对应三个主设置。FD 为固定重复，FJ 为固定扰动。B 和 I 分别为 Bullet 和 Isaac。A 为冻结源模型，O 为 Oracle，U 为均匀随机，N 为历史 Isaac 原生模型，M 为历史适配，X 为开环，1 至 3 为同预算重训种子序号。不同标签不可合并计算成功率。各环节统计是曾满足该事件的回合数。空白表示不适用。
