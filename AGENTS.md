# FedGesture — AI Agent Collaboration & Engineering Guide

This file is the authoritative instruction set for any AI coding assistant working on **FedGesture** (EITP40: Machine Learning for Internet of Things, Lund University).

Before making changes, always read:
1. This file (`AGENTS.md`)
2. Current milestone & task board: `docs/AI_HANDOFF.md`
3. Device–host interface contract: `docs/protocol.md`

---

## 1. Course Objective & Non-Negotiable Requirements

- **Grade 4 target (On-Device Learning)**: Model parameters **must be genuinely updated on the Arduino microcontroller in C/C++** using local sensor data (e.g., on-device backpropagation / SGD). Do **not** fall back to PC-only training with inference-only deployment (that was Lab 3).
- **Grade 5 target (Federated Learning)**: Multiple boards train locally on their own users' gesture data (raw IMU trajectories stay on-device), upload model parameters + sample counts to a coordinator, aggregate via weighted **FedAvg**, and receive the updated global model back for further rounds and evaluation.
- **Transport rollout**: Phase 1 uses **USB Serial + Python PC Coordinator** for reliability and visualization (with all gradient updates still executing on Arduino). BLE transport is a Phase 2 stretch goal once Serial FedAvg is verified end-to-end.

---

## 2. Target Hardware & Embedded Constraints

- **Board**: Arduino Nano 33 BLE Sense (nRF52840, ARM Cortex-M4F @ 64 MHz with FPU, **256 KiB SRAM**, **1 MiB Flash**).
- **IMU**: Default library is `Arduino_LSM9DS1` (Rev1, ~119 Hz accel/gyro). Keep sensor calls isolated so switching to `Arduino_BMI270_BMM150` (Rev2) requires minimal edits if a borrowed second board is Rev2.
- **RAM discipline**:
  - Arduino Mbed OS + Serial + IMU drivers consume ~55–75 KiB SRAM (more if BLE is enabled).
  - Keep total user-allocated RAM (model weights + gradients + momentum + replay buffer + capture buffers) **under 40 KiB**.
  - **Never allocate large arrays (> 512 B) on the local stack** inside Arduino functions (Mbed OS thread stack can overflow silently); use `static` or file-scope buffers instead.
- **Arduino IDE convention**: Every `.ino` file must live inside a folder with the exact same name (e.g., `firmware/fedgesture_node/fedgesture_node.ino`).

---

## 3. Architecture & Interface Contract

- **Feature pipeline (`firmware/fedgesture_node/features.h`)**:
  - 6-axis IMU (`ax, ay, az, gx, gy, gz`) gesture window linearly resampled to `6 steps × 6 channels = 36` features.
- **Model (`firmware/fedgesture_node/config.h` & `mlp_trainer.h`)**:
  - Compact pure-C++ 2-layer MLP: `36 -> 16 -> 5` (**677 float32 parameters**, 2,708 bytes).
  - Flattened weight layout order is fixed as **`W1[16][36] -> b1[16] -> W2[5][16] -> b2[5]`** (row-major).
- **Contract rule**: Any change to class list, feature dimension, MLP layer sizes, weight ordering, or Serial command format **must** be updated simultaneously in `firmware/fedgesture_node/config.h` and `docs/protocol.md`, and noted in `docs/AI_HANDOFF.md`.

---

## 4. Scientific & Experimental Rigor

- **No data leakage**: Always split train and test sets by **independent collection sessions** (and/or distinct users), never by randomly splitting overlapping or contiguous frames from a single continuous capture.
- **Standardization**: Compute feature scaling/standardization parameters strictly from the training split (or use fixed physical scaling as in `features.h`), and apply identically to test/inference data.
- **Evidence & honesty**:
  - Clearly distinguish **verified hardware/experimental results** from **estimates or unverified assumptions**.
  - Do not claim federated learning always improves accuracy; design fair evaluations comparing: (1) 1-NN template baseline, (2) independently trained local models (same-user & cross-user), (3) FedAvg global model (+ optional local few-shot fine-tuning), and (4) centralized upper bound.
- **Metrics to log**: Accuracy, Macro-F1, confusion matrices, false activations on `Idle_Disturb`, on-device training time (ms), weight delta norm `||dW||_2`, peak SRAM estimate, and bytes transmitted per round.

---

## 5. Team Workflow & Handoff Protocol

- **Parallel work split**:
  - **Firmware track**: `firmware/gesture_sensor_check/`, `firmware/fedgesture_node/`
  - **Host & Evaluation track**: `coordinator/`, `experiments/`
  - **Documentation**: `docs/proposal/`, `docs/report/`, `docs/protocol.md`
- **Git hygiene**:
  - Pull before starting (`git pull`), commit small focused changes, and avoid committing `.venv/`, build artifacts, or temporary logs (already listed in `.gitignore`).
  - Do not overwrite raw collected datasets in `data/raw/`; use immutable filenames like `userA_board1_session1.csv`.
- **Updating handoff state**: After completing any milestone, changing a protocol/hyperparameter, or running hardware experiments, update `docs/AI_HANDOFF.md` with exact results, changed files, and next actions.
