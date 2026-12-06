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
- **正式双用户数据集已采集并入库（2026-12-06）**：
  - User A / Board 1：`data/raw/userA_board1_train.csv`（100 条，5 类 × 20）与 `userA_board1_test.csv`（50 条，5 类 × 10）
  - User B / Board 2：`data/raw/userB_board2_train.csv`（100 条，5 类 × 20）与 `userB_board2_test.csv`（50 条，5 类 × 10）
- **基线、联邦消融与集中式上限对比（已复现生成）**：
  - 汇总数据表：[baseline_comparison.csv](../../results/tables/baseline_comparison.csv)（由 `experiments/eval_baselines.py` 自动生成）
  - 定量漂移与误差根因分析：[dataset_shift_analysis.md](../../results/logs/dataset_shift_analysis.md)
  - 核心实测结论（离线等价复现 + 硬件 BLE 5 轮已跑通）：
    - `1-NN (Local A / Local B)`：Mean `90.0%` / `67.0%`（B 测 A 暴跌至 `36.0%`，且需共享样本不满足隐私要求）
    - `Local MLP (User A only)`：A=`84.0%`, B=`82.0%`, Mean=`83.0%` (`F1=0.829`)
    - `Local MLP (User B only)`：A=`36.0%`, B=`98.0%`, Mean=`67.0%` (`F1=0.621`)
    - `FedAvg (R=5, E=10, lr=0.05)`：A=`68.0%`, B=`98.0%`, Mean=`83.0%` (`F1=0.820`) — 出现 Client Drift，大量温和动作被误判为 `4:Disturb`
    - `FedAvg (R=10, E=5, lr=0.05)`：A=`84.0%`, B=`98.0%`, **Mean=`91.0%` (`F1=0.906`)** — 相同 50-epoch 计算量下抑制 Client Drift，显著超越单板本地模型
    - `FedAvg (R=5, E=10) + 5ep Fine-Tune`：A=`82.0%`, B=`98.0%`, **Mean=`90.0%` (`F1=0.890`)**
    - `Centralized MLP (Pooled A+B)`：A=`78.0%`, B=`98.0%`, Mean=`88.0%` (`F1=0.882`)
- **待补充（下一次真机 `R=10, E=5` BLE 联调后归档）**：
  - 真实双板 BLE 10 轮日志 `results/logs/stage3_ble_fedavg_*.csv`（含每轮实测 `up_ms / down_ms / retries`）；
  - 5×5 混淆矩阵高清图与收敛曲线图（`results/figures/`）；
  - 未见第三人 Zero-shot vs Few-shot（3–5 shot）板上微调曲线。

## 4. Deviations from the Initial Plan（计划偏差与工程权衡）
- **2026-11-26（窗口长度调整）**：原规划捕获窗口约 1.0 s（140 帧），阶段 0 实测发现 `Circle` 手势常达 1.5 s 并被截断，因此将最大采集缓冲扩大至 **220 帧（~1.85 s）**，保证完整捕获画圈轨迹同时不增加重采样后的 36 维特征存储开销。
- **2026-11-26（触发算法升级 & 多握姿回放池扩容）**：首轮实测发现纯水平向右挥（`Swipe_Right`）触发灵敏度偏低。物理根因是原标量判据 `||a| - 1g|` 存在垂直重力正交压缩（如 0.6 g 纯水平加速仅产生 `sqrt(0.6^2+1^2)-1 = 0.166 g` 变化）。改用**三维低通重力跟踪 + 真 3D 线性加速度** `|a - g_est|`（阈值 `0.35 g / 90 °/s`，动作中冻结重力估计），彻底消除水平平移盲区且兼容任意握持倾角；同时利用实测 SRAM 裕量（原仅占 35%），将板载回放池从 `100/50` 扩至 **`180/75`** 以支持多握持方向增强训练。
- **2026-12-06（USB-CDC 串口分片修复 & 提前落地纯板对板 BLE 联邦）**：原计划 Phase 1 仅用 PC 串口做 FedAvg、BLE 作为可选扩展；实际提前跑通了**两块 Arduino 之间的纯板对板 BLE 无线参数共享与板端 FedAvg**（`firmware/fedgesture_ble_node/`，每包 20 B 二进制分片 × 170 包 + 校验和）。同时在批量导入 CSV 时发现整行 ~320 B 会溢出 Mbed OS 256 B USB-CDC RX 缓冲，改为 55 B 分片 + 重试根治。针对初轮 5 轮 BLE 联调中的不对称掉点，通过定量分布分析定位出跨用户握姿差异、重力直流分量主导、`Disturb` 能量偏高、长尾拖窗与 `R=5, E=10` 的 Client Drift 根因，并验证 `R=10, E=5` 与本地 5-epoch 微调可有效解决。
- **待补充**：后续任何模型超参、通信方式（串口 vs BLE）、硬件数量（单板 vs 双板）的变更均在此记录原因与日期。

## 5. Links to the Final Outcome
- **Git Repository**：`https://github.com/oahnewam/FedGesture`（待核对最终公开/可见性）
- **Video Demo**：`待录制上传后填入链接`
