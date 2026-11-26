# Results 目录说明（实验日志、汇总表与 Report 图表）

本目录保存 FedGesture 全流程产生的可复现实验输出，直接对接 [docs/report/README.md](../docs/report/README.md) 中的 3 页 Final Report。

## 子目录结构与命名约定

```text
results/
├── README.md
├── logs/          # 原始实验与串口运行日志（CSV）
├── tables/        # 整理后的报告汇总指标表（CSV / Markdown）
├── figures/       # 供 Report 直接插入的高清图表（PNG, >=300 DPI）
└── media/         # 轻量演示截图（大体积演示视频请勿直接 commit，链接记入 evidence_log.md）
```

## 标准文件清单与字段说明

### 1. `logs/`（原始实验日志）
| 文件名 | 产出阶段 | 对应 Report 章节 | 关键列 |
| :--- | :---: | :---: | :--- |
| `stage0_sensor_check.csv` *(已归档)* | 阶段 0 | Task 1 / Deviations | `id, gesture_class, gesture_name, dur_ms, frames, peak_da_g, peak_gyro_dps, dom_acc_axis, dom_gyro_axis, clipped` |
| `stage2_odl_training.csv` | 阶段 2 | Task 2 / Task 3 | `run_id, user, epoch, train_loss, train_acc, elapsed_ms, delta_w_norm` |
| `stage3_fedavg_rounds.csv` | 阶段 3 | Task 2 / Task 3 | `round, board_id, n_samples, local_loss, local_acc, cross_acc, comm_bytes, round_ms` |
| `stage3_fewshot_adapt.csv` | 阶段 3/4 | Task 3 | `unseen_user, shots_per_class, before_acc, after_acc, adapt_ms` |

### 2. `tables/`（报告指标汇总表）
- `hardware_overhead.csv`：Flash（B / %）、静态 SRAM（B / %）、特征提取耗时（ms）、单次推理耗时（ms）、单轮训练耗时（ms）、每轮联邦通信量（B）。
- `baseline_comparison.csv`：`1-NN`、`Local-Only (User A / User B)`、`FedAvg`、`FedAvg + Few-Shot`、`Centralized Upper Bound` 在同用户、跨用户、未见用户测试集上的 Accuracy、Macro-F1 与 False Activation Rate。

### 3. `figures/`（报告高清配图，由 `experiments/plot_results.py` 生成）
- `fig1_imu_waveforms.png`：5 类手势的 6 轴 IMU 典型波形对比（Task 1）。
- `fig2_odl_loss_curve.png`：板上从零训练的 Loss 与准确率收敛曲线（Task 2）。
- `fig3_method_comparison.png`：4 种方法的同用户 / 跨用户准确率与 Macro-F1 柱状对比（Task 3）。
- `fig4_confusion_matrices.png`：Local-Only vs FedAvg 跨用户 5×5 混淆矩阵对比（Task 3）。
- `fig5_fewshot_adaptation.png`：未见第三人 0/3/5-shot 板上微调提升曲线（Task 3）。
