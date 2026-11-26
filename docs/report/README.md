# Final Report 对接指南（3 页课程报告）

本目录集中管理 EITP40 Final Report 的官方模板、实测证据台账与最终稿件，并将报告的每一章精确映射到仓库内的数据、日志和图表文件，确保收尾写报告时**所有数据有据可查、图表一键对接**。

## 目录内容

- [report_template.docx](report_template.docx)：课程官方 3 页报告模板。
- [evidence_log.md](evidence_log.md)：持续更新的实测参数、实验结论、硬件资源占用与计划偏差台账。
- `FedGesture_Report.docx` / `FedGesture_Report.pdf`：最终 3 页报告成稿（收尾阶段生成）。

---

## Report 章节与项目数据对接表

| Report 章节 | 需要写入的核心内容 | 对应仓库文件 / 数据来源 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **Overview of the Project** | 问题背景、跨用户 Non-IID 痛点、纯 C++ 板上从头训练 + FedAvg 目标与系统架构 | [FedGesture_Proposal.docx](../proposal/FedGesture_Proposal.docx)、[README.md](../../README.md) | 已就绪 |
| **Task 1: Data Collection** | 传感器与实测采样率（~119.3 Hz）、5 类手势实测时长/幅值/主轴正交性、触发门限标定、按独立 Session 防泄漏划分与样本分布 | [stage0_sensor_check.csv](../../results/logs/stage0_sensor_check.csv)、[data/README.md](../../data/README.md)、`data/raw/*.csv`、`results/figures/fig1_imu_waveforms.png` | 阶段 0 已落盘；正式数据集待采集 |
| **Task 2: ML Algorithm & IoT Implementation** | 36 维线性重采样特征、`36→16→5`（677 参数）纯 C++ 板上从零训练（无 PC 预训练）、SRAM 回放池与优化器、USB 串口（及可选 BLE）FedAvg 协议、编译 Flash/SRAM 与实测训练/推理/通信耗时 | [config.h](../../firmware/fedgesture_node/config.h)、[features.h](../../firmware/fedgesture_node/features.h)、[mlp_trainer.h](../../firmware/fedgesture_node/mlp_trainer.h)、[protocol.md](../protocol.md)、`results/logs/stage2_odl_training.csv`、`results/tables/hardware_overhead.csv` | 架构已锁定；板上实测待补充 |
| **Task 3: Evaluation and Results** | 4 方法对比（1-NN vs Local-Only vs FedAvg vs Centralized Upper Bound）、同用户与跨用户准确率、Macro-F1、5×5 混淆矩阵、未见第三人 Few-shot 板上微调曲线、日常拿放误触发率（FAR） | `results/logs/stage3_fedavg_rounds.csv`、`results/tables/baseline_comparison.csv`、`results/figures/fig2_*.png`–`fig5_*.png` | 待实验产出 |
| **Deviations from the Initial Plan** | 与 Proposal 的所有偏差及客观工程原因（如窗口从 140 帧扩至 220 帧、串口 vs BLE 实际取舍、单/双板硬件情况、从桌面振动预测试转向手势的客观依据等） | [evidence_log.md](evidence_log.md) 第 4 节、[AI_HANDOFF.md](../AI_HANDOFF.md) 第 1 节 | 持续登记中 |
| **Links to the Final Outcome** | 演示视频链接（Video Demo）与 GitHub 仓库链接 | [evidence_log.md](evidence_log.md) 第 5 节 | GitHub 已填；Video 待录制 |

---

## 写报告前的核对清单（Checklist）

1. **所有数据严禁手编**：表格数字直接来自 `results/tables/*.csv` 和 `results/logs/*.csv`。
2. **重要合规点写清楚**：明确声明模型参数**完全在 Arduino 上从随机初始化开始训练（no PC pretraining）**，PC 仅用于 FedAvg 算术聚合与离线基线对照。
3. **大视频不进 Git**：演示视频请上传至云盘/YouTube（Unlisted）/LU 平台后，把链接填入 [evidence_log.md](evidence_log.md) 第 5 节，不要直接把几十 MB 的 `.mp4` 提交到仓库。
4. **严格控制 3 页**：最终基于 `report_template.docx` 排版并导出 PDF 核对页数为 3 页。
