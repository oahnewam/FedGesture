# FedGesture — On-Device & Federated Gesture Learning on Arduino Nano 33 BLE Sense

**Course**: EITP40 — Machine Learning for Internet of Things (Lund University)  
**Hardware**: Arduino Nano 33 BLE Sense (nRF52840, Cortex-M4F @ 64 MHz, 256 KiB SRAM, 1 MiB Flash, LSM9DS1 6-axis IMU)

## Project Goal

FedGesture investigates **true on-device training** (C++ backpropagation on microcontroller) and **federated learning (FedAvg)** for personalized IMU gesture recognition across users:

- **4-grade milestone (On-Device Learning)**: Each board extracts compact spatiotemporal features from 6-axis IMU gesture trajectories and trains/fine-tunes a lightweight C++ MLP directly on the MCU from random weights (no offline PC pretraining required), adapting to new users or custom gestures on the spot.
- **5-grade milestone (Federated Learning)**: Multiple boards train locally on different users' gesture data (natural Non-IID differences in grip angle, handedness, and motion speed) without transmitting raw motion traces. A coordinator aggregates model weights via weighted FedAvg and redistributes the updated global model back to all boards.

## Target Gesture Set (Draft)

| ID | Class | Description |
| :---: | :--- | :--- |
| 0 | `Swipe_Left` | Horizontal swipe to the left |
| 1 | `Swipe_Right` | Horizontal swipe to the right |
| 2 | `Circle` | Circular motion in the air |
| 3 | `Flip_Shake` | Wrist flip or short double shake |
| 4 | `Idle_Disturb` | Picking up, resting, or accidental hand movement |

## Planned On-Device Architecture (Budget)

- **Input**: 6-axis IMU (3-axis accel + 3-axis gyro), ~1.0 s window, linearly resampled to `6 time steps × 6 channels = 36` normalized features.
- **Model**: Lightweight C++ MLP `36 -> 16 -> 5` (**677 float32 parameters**).
- **Memory**: Weights + gradients + momentum ≈ `7.9 KiB`; on-device replay buffer (100 samples) ≈ `14.4 KiB`; total user RAM budget `< 30 KiB` (well within 256 KiB SRAM).
- **Communication**: Full model upload/download is `677 × 4 B = 2.71 KB` per federated round (Phase 1: USB Serial + PC Coordinator; Phase 2 optional: BLE).

## Repository Structure

```text
FedGesture/
├── AGENTS.md                     # AI coding assistant rules & embedded constraints
├── CLAUDE.md                     # Pointer to AGENTS.md for Claude Code users
├── README.md
├── .gitignore
├── requirements.txt
├── docs/
│   ├── AI_HANDOFF.md             # Live project status, decision history & next tasks for AI handoff
│   ├── protocol.md               # Serial/BLE command & weight-sync interface contract
│   ├── proposal/                 # 1-page project proposal
│   └── report/                   # Final report & presentation materials
├── firmware/
│   ├── gesture_sensor_check/     # Minimal IMU signal & trigger sanity test
│   └── fedgesture_node/          # Main Arduino C++ on-device learning & FL node firmware
│       ├── fedgesture_node.ino
│       ├── config.h
│       ├── features.h
│       ├── mlp_trainer.h
│       └── protocol.h
├── coordinator/
│   ├── collect_data.py           # Guided session-based data collection via Serial
│   ├── fedavg_server.py          # Multi-board FedAvg coordinator (USB Serial / BLE)
│   └── live_dashboard.py         # Real-time demo visualization
├── experiments/
│   ├── eval_baselines.py         # 1-NN baseline, local-only vs FedAvg vs centralized upper bound
│   └── plot_results.py           # Figures for report (confusion matrices, adaptation curves)
├── data/
│   ├── raw/                      # Session-separated raw recordings (userX_sessionY.csv)
│   └── processed/                # Extracted features & splits
└── results/                      # Saved plots, logs, and weight snapshots
```

## Quick Start

1. **Arduino IDE**: Install board package `Arduino Mbed OS Nano Boards` and library `Arduino_LSM9DS1` (or `Arduino_BMI270_BMM150` for Rev2).
2. **Python Environment** (for coordinator & offline evaluation):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Hardware Check**: Upload `firmware/gesture_sensor_check/gesture_sensor_check.ino` and open Serial Monitor at `115200 baud`.
4. **Board-to-Board BLE Federated Learning**: Follow [docs/BLE_FEDAVG_GUIDE.md](docs/BLE_FEDAVG_GUIDE.md) for the step-by-step two-PC / two-board BLE FedAvg workflow.
