# FedGesture — Board-to-Board BLE 无线联邦学习操作与双人分工指南

本文档用于指导两位成员在 **两台独立电脑 + 两块 Arduino Nano 33 BLE Sense** 上，完成 100% 板上从零训练与 **纯板对板 BLE 无线参数共享（FedAvg）**。

```text
  电脑 1 (队友 / Board 1 Console)        电脑 2 (你 / Board 2 Console)
          │ USB Serial                          │ USB Serial
          ▼                                     ▼
  Board 1 (BLE Central / Aggregator) ◄══ BLE ══► Board 2 (BLE Peripheral / Worker)
  本地训练 + 板端算加权 FedAvg          仅传 677 权重      本地训练 + 广播等待同步
                                    (2.71 KB / 170×20B)
```

> **核心原则**：
> - 原始手势轨迹永不离开各自板子；PC 绝不训练模型、也不转发模型权重。
> - **同步口诀**：每次启动都是 **Board 2（Peripheral 从节点）先启动开广播** → **2–5 秒后 Board 1（Central 聚合主节点）再启动扫描连接**。

---

## 一、烧录准备（各自在自己电脑完成，仅首次 2 分钟）

| 步骤 | 队友（电脑 1 + **Board 1 · Central**） | 你（电脑 2 + **Board 2 · Peripheral**） |
| :--- | :--- | :--- |
| **1. 拉取最新代码** | `git pull origin main` | `git pull origin main` |
| **2. 检查依赖库** | Arduino IDE 已装 `Arduino_LSM9DS1` 与 `ArduinoBLE`；Python 已装 `pyserial` | 同左 |
| **3. 设定角色宏** | 打开 `firmware/fedgesture_ble_node/fedgesture_ble_node.ino`<br>确保第 24 行：`#define NODE_ROLE_CENTRAL 1` | 打开 `firmware/fedgesture_ble_node/fedgesture_ble_node.ino`<br>确保第 24 行：`#define NODE_ROLE_CENTRAL 0` |
| **4. 烧录固件** | 选择端口点击 **Upload** *(顺手记录底部 Flash / SRAM 写入 Report)* | 选择端口点击 **Upload** *(顺手记录底部 Flash / SRAM 写入 Report)* |
| **5. 确认本地数据** | `data/raw/` 下有 `userA_board1` 的 `train.csv` 与 `test.csv` | `data/raw/` 下有 `userB_board2_train.csv`（100 条）与 `userB_board2_test.csv`（50 条） |

---

## 二、模式 A：Python 全自动 5 轮 BLE 联邦（推荐 — 自动存 Report 日志）

> **重要**：运行前，**两台电脑必须先关闭 Arduino IDE 的 Serial Monitor**！（将 `COMx` / `COMy` 和 CSV 文件名替换成各自实际值。）

### 第 1 步：Board 2（Peripheral）先启动
```powershell
cd "<你的路径>\FedGesture"

python coordinator/ble_fedavg_runner.py `
  --role peripheral --port COM4 `
  --rounds 5 --local-epochs 10 --lr 0.05 `
  --train-csv data/raw/userB_board2_train.csv `
  --test-csv data/raw/userB_board2_test.csv
```
*(可选：追加 `--cross-test-csv data/raw/userA_board1_test.csv`，联邦结束后自动评测跨用户准确率。)*

### 第 2 步：等 3 秒后，Board 1（Central）启动
```powershell
cd "<你的路径>\FedGesture"

python coordinator/ble_fedavg_runner.py `
  --role central --port COM5 `
  --rounds 5 --local-epochs 10 --lr 0.05 `
  --train-csv data/raw/userA_board1_train.csv `
  --test-csv data/raw/userA_board1_test.csv
```
*(可选：追加 `--cross-test-csv data/raw/userB_board2_test.csv`，联邦结束后自动评测跨用户准确率。)*

### 自动执行流程（全程约 45–60 秒）
1. 各自 2 秒灌入本地 CSV 到板载 SRAM（只传数据不传权重）→ 两板同步 `INIT 42` 相同随机初始化 → 记录 Round 0 初始盲测（~20%）；
2. 循环 **5 轮**：各自在芯片上 `TRAIN 10 0.05` → 记录聚合前准确率 → **Board 2 开启 `BLE_SERVE`，Board 1 执行 `BLE_FEDAVG` 无线拉取 2.71 KB 权重并在板端计算样本加权 FedAvg 后无线推回**（校验和核验 + 失败自动重试 3 次）→ 记录聚合后全局准确率；
3. 自动保存日志至 `results/logs/stage3_ble_fedavg_<role>_<timestamp>.csv`。

*(注：若答辩现场两块板插在同一台电脑，可用单条命令 `--role both --central-port COM5 --peripheral-port COM4 ...` 一键同时触发两块板，权重依然 100% 走真 BLE 无线传输。)*

---

## 三、模式 B：免 Python 纯 Arduino Serial Monitor 演示

提前用 `coordinator/load_dataset.py` 将各自 CSV 恢复到板子 SRAM，然后各自打开 Arduino IDE 的 **Serial Monitor（`115200 baud` + `Newline`）**：

1. **Board 2 先发送**：`BLE_WORKER 5 10 0.05 42`
2. **Board 1 等 2 秒后发送**：`BLE_MASTER 5 10 0.05 42`
3. 等待 5 轮自动完成（观察两块板 `global_sum` / `new_sum` 一致且测试准确率上升）；
4. 两边同时发送 **`LIVE_ON`**，**交换两块板现场互挥 5 类手势**验证跨用户泛化（测完发 `LIVE_OFF`）。

---

## 四、跑完后一键生成 Report 高清图表

两位成员将 `results/logs/stage3_ble_fedavg_*.csv` 推上 GitHub 汇总后，运行：

```powershell
python experiments/plot_ble_fedavg.py --logs results/logs/stage3_ble_fedavg_*.csv
```

将在 `results/figures/` 自动生成：
- `fig2_ble_fedavg_convergence.png`（5 轮 BLE 联邦收敛曲线）
- `fig3_ble_comm_overhead.png`（每轮 BLE 上行/下行耗时柱状图）

---

## 五、Report 留档核对（Task 2 / Task 3 / Video Demo）

1. 记录烧录 `fedgesture_ble_node.ino` 后的 **Flash / SRAM 编译占用** 至 `results/tables/hardware_overhead.csv`（与无 BLE 版本对比）。
2. 提交两台电脑生成的 `results/logs/stage3_ble_fedavg_*.csv` 至 GitHub。
3. 跑多轮无线联邦与互换板子 `LIVE_ON` 演示时，顺手录制 30 秒视频留作 Final Report `Links to the Final Outcome: Video Demo`。
