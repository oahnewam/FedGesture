# FedGesture 数据集录制目录（`data_collection/`）

本目录用于一键录制标准的 **每类 20 条训练集（TRAIN，共 100 条）+ 每类 10 条独立测试集（TEST，共 50 条）**，输出的 `.csv` 文件直接保存在**当前文件夹内**。

> 该容量（100 训 + 50 测 = 150 条）已按 Nano 33 BLE Sense 内存精确核算，既能覆盖多握姿，也为后续接入 **BLE 蓝牙传输**预留了 >110 KiB 运行时安全内存。

---

## 一、准备工作（仅首次需要）

1. 用 Arduino IDE 给板子烧录最新版 `../firmware/fedgesture_node/fedgesture_node.ino`（队友的第二块板记得把第 24 行改成 `NODE_ID = 2`）。
2. 安装 `pyserial`（若已安装可跳过）：
   ```powershell
   pip install pyserial
   ```
3. **运行录制脚本前，务必先关闭 Arduino IDE 的 Serial Monitor**（串口不能被两个程序同时占用）。

---

## 二、一键开始录制

在终端进入本文件夹运行：

```powershell
cd "C:\Users\oahne\OneDrive\Desktop\course\MLforIOT\lab\FedGesture\data_collection"
python record_dataset.py
```

脚本会自动扫描并推荐 Arduino 串口，引导你依次完成：
1. 输入用户代号（如 `userA` / `userB`）与板子编号（`board1` / `board2`）；
2. 平放静止 2 秒校准陀螺仪零偏；
3. 依次录制 5 类 **TRAIN（每类 20 条，共 100 条）**，每类完成后支持按 `u` 撤销最后 1 条、按 `r` 整类重录，并实时写盘防丢；
4. 提醒**放下板子重新握持（防数据泄漏）**后，录制 5 类 **TEST（每类 10 条，共 50 条）**；
5. 录完可选直接触发一次板上从零训练（`INIT 42 → TRAIN 60 0.05 → EVAL`），当场检验数据集质量和 5×5 混淆矩阵！

### 可选命令行参数
```powershell
# 直接指定端口与用户，跳过交互提问
python record_dataset.py --port COM5 --user userA --board board1

# 只单独补录测试集（或只录训练集）
python record_dataset.py --port COM5 --user userA --board board1 --only test
```

---

## 三、输出的 CSV 文件（自动保存在本文件夹内）

- `<user>_<board>_train.csv`（100 条：5 类 × 20 条）
- `<user>_<board>_test.csv`（50 条：5 类 × 10 条）
- 若存在同名文件，会自动追加时间戳后缀，绝不误覆盖旧数据。

这些 CSV 与 `../coordinator/load_dataset.py` **100% 兼容**，演示前或重启板子后可 2 秒回灌进板子 SRAM：
```powershell
python ../coordinator/load_dataset.py --port COM5 --pool TRAIN --clear --init-seed 42 --csv data_collection/userA_board1_train.csv
python ../coordinator/load_dataset.py --port COM5 --pool TEST  --clear --csv data_collection/userA_board1_test.csv
```

---

## 四、5 个动作录制规范提醒

| ID | 类别 | 要点 |
| :---: | :--- | :--- |
| `0` | `Swipe_Left` | 水平干脆向左挥出 20–30 cm，停稳等灯灭后**慢速**回中位 |
| `1` | `Swipe_Right` | 水平干脆向右挥出 20–30 cm，停稳等灯灭后**慢速**回中位 |
| `2` | `Circle` | 空中顺时针利落画完整一圈（~1.0–1.4 s）并停稳 |
| `3` | `Flip_Shake` | 原地快速翻腕 180° 再翻回正面（力度适中不猛甩） |
| `4` | `Idle_Disturb` | **轻度**日常干扰：轻拿、轻放、小幅调姿（避免大幅甩动侵占有效手势！） |
