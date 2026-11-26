# Data 目录说明（数据集组织与防泄漏规范）

本目录用于保存按用户与独立采集会话（Session）组织的手势数据，支撑 Final Report 的 **Task 1: Data Collection** 与 **Task 3: Evaluation and Results**。

> **重要合规说明**：本项目的板端模型（`firmware/fedgesture_node/`）**100% 在 Arduino 板上从随机初始化权重从零训练**，绝不从本目录向板子导入 PC 预训练模型。本目录的 CSV 数据仅用于：① 可复现地记录数据集统计（Task 1）；② 离线计算 1-NN 与集中式上限等对照基线及绘制报告图表（Task 3）。

## 子目录说明

- `raw/`：通过 `coordinator/collect_data.py` 采集保存的独立 Session 原始/重采样样本文件。
  - **推荐命名**：`userA_s1.csv`, `userA_s2.csv`, `userA_s3.csv`, `userB_s1.csv`, `userB_s2.csv`, `userB_s3.csv`, `userC_unseen_s1.csv`
- `processed/`：合并清洗后的特征表与固定的 Train / Held-out Test 划分索引，确保所有基线在完全同一批留出样本上公平比较。

## 类别编码（与 `firmware/fedgesture_node/config.h` 严格一致）

| `class_id` | `class_name` | 说明 |
| :---: | :--- | :--- |
| `0` | `Swipe_Left` | 向左干脆挥手 |
| `1` | `Swipe_Right` | 向右干脆挥手 |
| `2` | `Circle` | 空中画一圈（建议 1.0–1.5 s 内完成） |
| `3` | `Flip_Shake` | 快速翻腕或短促摇两下（力度适中避免 ±4 g 削波） |
| `4` | `Idle_Disturb` | 日常拿放、轻移或小幅握姿调整（**注意幅度克制**，避免录成大幅横向甩动或 180° 翻转，否则易导致真实手势被误判为干扰） |

## 防数据泄漏划分原则（写入 Report Task 1）

1. **按独立 Session 划分**：每个 Session 结束后放下板子并重新握持，禁止将同一连续采集会话随机切分进训练和测试集。
2. **默认划分**：每人采集 3 个独立 Session（`s1 + s2` 用于训练，`s3` 严格留出作同用户测试）；`userA` 模型在 `userB_s3` 上评估跨用户泛化，`userC_unseen_s1` 评估未见第三人与少样本板上微调。
3. **特征缩放不泄漏**：若使用均值/标准差标准化，统计量只能从训练集计算；当前固件默认使用固定物理量程缩放（`accel / 4.0 g`, `gyro / 500 deg/s`），天然免于跨节点统计量不一致。
