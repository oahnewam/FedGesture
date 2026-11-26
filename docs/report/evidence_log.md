# FedGesture — Final Report 素材与实验证据台账

本文件按 `report_template.docx`（3 页）章节实时登记实测数据、硬件指标、图表路径与计划偏差，写 Final Report 时直接引用，不靠回忆。

---

## 1. Task 1: Data Collection 证据
- **日期**：2026-11-26（阶段 0 硬件可行性与参数标定）
- **原始数据文件**：[stage0_sensor_check.csv](../../results/logs/stage0_sensor_check.csv)（15 条结构化实测记录，完整规范见 [results/README.md](../../results/README.md) 与 [docs/report/README.md](README.md)）
- **实测采样率**：LSM9DS1 配对 6 轴（3 轴加速度计 + 3 轴陀螺仪）实测 ODR ≈ **119.3 Hz**（1500 ms 采 179 帧）。
- **5 类动作实测特征范围**（每类 3 次，`gesture_sensor_check.ino`）：
  - `Swipe_Left` (ID 1–3)：666–767 ms (98–110 帧)，`Peak_dA` 1.03–1.23 g，`Peak_G` 329–351 °/s，主轴 `Acc=X, Gyro=Y/Z`，无削波。
  - `Swipe_Right` (ID 4–6)：371–852 ms (63–120 帧)，`Peak_dA` 1.19–1.28 g，`Peak_G` 252–314 °/s，主轴 `Acc=X, Gyro=Y`，无削波。
  - `Circle` (ID 7–9)：1500–1501 ms (179 帧，触及 1.5 s 上限)，`Peak_dA` 0.54–0.69 g，`Peak_G` 128–156 °/s，主轴 `Acc=Z, Gyro=Z`，无削波。
  - `Flip_Shake` (ID 10–12)：767–1029 ms (110–141 帧)，`Peak_dA` 2.81–3.65 g，`Peak_G` 244–405 °/s，主轴 `Acc=Y, Gyro=X`，ID 10 触发一次 ±4 g 削波。
  - `Idle_Disturb` (ID 13–15)：160–902 ms (38–126 帧)，`Peak_dA` 0.33–2.63 g，`Peak_G` 157–215 °/s，主轴 `Acc=Z, Gyro=X/Y`。
- **由此锁定的采集参数**（见 `firmware/fedgesture_node/config.h`）：`ACC_TRIG_G = 0.45 g`、`GYRO_TRIG_DPS = 110 °/s`、`END_SILENCE_MS = 150 ms`、`MAX_RAW_FRAMES = 220`（~1.85 s）。
- **待补充**：各用户各 Session 实际样本数、原始 CSV 文件清单、动作波形对比截图（Serial Plotter）。

## 2. Task 2: ML Algorithm & IoT Implementation 证据
- **训练范式**：100% 板上纯 C++ 从零训练（随机种子初始化，无 PC 预训练）。
- **模型规模**：`36 → 16 → 5` 两层 MLP，**677 个 `float32` 参数**（单轮联邦权重负载 2,708 B ≈ 2.71 KB）。
- **已实测编译资源占用（2026-11-26，`fedgesture_node.ino` 烧录至 nRF52840-QIAA）**：
  - 数据文件：[hardware_overhead.csv](../../results/tables/hardware_overhead.csv)
  - **Flash**：`113,656 B / 983,040 B`（**11%**）
  - **静态 SRAM（含 Mbed OS + Serial + LSM9DS1 + 全部 MLP 权重/梯度/动量与 150 条特征回放池）**：`92,720 B / 262,144 B`（**35%**），剩余 `169,424 B`（~165.5 KiB）裕量充裕。
- **已实测单板从头训练性能（2026-11-26，Run 1，User A / Board 1，50 训练 + 25 留出测试）**：
  - 原始日志：[stage2_odl_training.csv](../../results/logs/stage2_odl_training.csv)
  - **训练耗时**：40 epochs（`lr=0.05, batch=8, momentum=0.85, n=50`）仅耗 **`699 ms`**；权重更新范数 **`||dW||_2 = 7.5324`**（证明全部 677 参数真实在板端更新）。
  - **收敛轨迹**：Loss 从 `1.5742`（Epoch 1）降至 `0.2512`（Epoch 10）再至 `0.0376`（Epoch 40）；Train Acc 从 `44.0%` 升至 `100.0%`。
  - **推理延迟**：单次 MLP 前向推理平均 **`192.4 μs`（0.192 ms）**。
  - **训练前后对比（独立留出测试集 n=25）**：
    - 训练前（随机权重，零 PC 预训练）：`Acc = 28.00%`, `Macro-F1 = 0.2260`, `FAR = 40.00%`
    - 训练后（纯 C++ 板上从零训完）：**`Acc = 100.00%` (25/25)**, **`Macro-F1 = 1.0000`**, **`FAR = 0.00%`**（5×5 混淆矩阵全对角）
  - *严谨说明*：以上为单用户单板留出测试验证（锁定 4 分 ODL 闭环），跨用户与多 Session 泛化仍需在下一阶段正式评测。
- **待补充**：
  - 串口单轮 FedAvg 通信耗时（ms）与传输校验成功率（以及是否扩展 BLE）。

## 3. Task 3: Evaluation and Results 证据
- **待补充（采集并实验后立刻填）**：
  - 4 种方法对比表（1-NN、Local-Only、FedAvg、Centralized Upper Bound）的同用户 / 跨用户准确率与 Macro-F1；
  - 5×5 混淆矩阵图（`results/`）；
  - 连续佩戴/日常拿放的 False Activation Rate；
  - 未见第三人 Zero-shot vs Few-shot（如 3-shot / 5-shot）板上微调曲线。

## 4. Deviations from the Initial Plan（计划偏差与工程权衡）
- **2026-11-26（窗口长度调整）**：原规划捕获窗口约 1.0 s（140 帧），阶段 0 实测发现 `Circle` 手势常达 1.5 s 并被截断，因此将最大采集缓冲扩大至 **220 帧（~1.85 s）**，保证完整捕获画圈轨迹同时不增加重采样后的 36 维特征存储开销。
- **2026-11-26（触发算法升级 & 多握姿回放池扩容）**：首轮实测发现纯水平向右挥（`Swipe_Right`）触发灵敏度偏低。物理根因是原标量判据 `||a| - 1g|` 存在垂直重力正交压缩（如 0.6 g 纯水平加速仅产生 `sqrt(0.6^2+1^2)-1 = 0.166 g` 变化）。改用**三维低通重力跟踪 + 真 3D 线性加速度** `|a - g_est|`（阈值 `0.35 g / 90 °/s`，动作中冻结重力估计），彻底消除水平平移盲区且兼容任意握持倾角；同时利用实测 SRAM 裕量（原仅占 35%），将板载回放池从 `100/50` 扩至 **`180/75`** 以支持多握持方向增强训练。
- **待补充**：后续任何模型超参、通信方式（串口 vs BLE）、硬件数量（单板 vs 双板）的变更均在此记录原因与日期。

## 5. Links to the Final Outcome
- **Git Repository**：`https://github.com/oahnewam/FedGesture`（待核对最终公开/可见性）
- **Video Demo**：`待录制上传后填入链接`
