# 阶段 4 研究成果归档

[毕业设计研究总报告](PROJECT_FINAL_REPORT.md) · [统一实验总表](EXPERIMENT_MASTER_TABLE.csv) · [技术验收](FINAL_PROJECT_ACCEPTANCE.md)

- [原始证据索引](EVIDENCE_INDEX.md) · [关键文件及哈希清单](ARTIFACT_INVENTORY.csv) · [离线数据核查](AUDIT_RESULTS.json)
- [贡献](RESEARCH_CONTRIBUTIONS.md) · [局限](LIMITATIONS.md) · [详细论文大纲](THESIS_OUTLINE.md)
- [论文图表、分母及来源](THESIS_FIGURE_INDEX.md) · [成功及失败视频索引](videos/README.md)

统一总表以每个训练运行、评价节点、策略或脚本任务为一行。空白表示该字段不适用或源记录未统计。训练行记录该运行的预算与更新，评价行记录冻结模型的检查点和实际执行轮数。汇总训练量请使用「实际执行在线步」与「计入去重在线步」。固定布局重复的轮数与实际不同布局数分列。源路径相对此目录。图表采用原归档 PDF 或直接从历史数据生成。

## 重建阶段 4 表格和图表

从项目根目录运行。脚本读取归档数据并把输出写到阶段 4。

    python 4-Graduation-Research-Summary/build_tables.py
    (
      source 3B-RandomLayout-DDPGBC/env.sh
      MPLCONFIGDIR=/tmp/surrol-stage4-mpl "$py" ../4-Graduation-Research-Summary/build_figures.py
    )
    python 4-Graduation-Research-Summary/audit_archive.py

历史实验的训练与独立推理入口、环境要求及预算见[证据索引](EVIDENCE_INDEX.md)中的每阶段协议和原目录复现说明。
