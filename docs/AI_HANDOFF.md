# FedGesture — AI Handoff & Status Board

- **Last updated**: 2026-12-06
- **Project phase**: Phase 2 Core Verified (4-grade ODL milestone passed on hardware!) — Next: Session CSV Dataset Collection & Serial FedAvg (5-grade FL)
- **Target course**: EITP40 Machine Learning for IoT (Lund University)

---

## 1. Decision History (Important Context for Teammate's AI)

1. **Why IMU Gestures (and NOT Desk-Tap Vibration)**:
   - We initially prototyped a desk-vibration tap classifier (`FedTap`) on Nano 33 BLE Sense at 119 Hz.
   - Real hardware benchmarking showed that while vibration was detectable up to ~1 m, cup-placement disturbances strongly overlapped with light taps at 119 Hz and overall 5-class on-device accuracy was unsatisfactory.
   - We pivoted early to **6-axis IMU handheld/wrist gestures (`FedGesture`)**, where macro hand motion (1–4 g, 100–500 deg/s) has much higher SNR at 119 Hz, allowing a tiny on-device C++ MLP (< 30 KiB RAM, 677 params) to converge fast and reliably.
   - **Do not propose pivoting back to desk-tap vibration** unless explicitly requested by the team.
2. **Hardware availability**:
   - Currently confirmed: **1× Arduino Nano 33 BLE Sense (Rev1, `Arduino_LSM9DS1`)**.
   - Pending: borrowing a **2nd board** for physical two-board Federated Learning. Firmware and coordinator must work cleanly on 1 board first (4-grade ODL milestone) and scale directly to 2+ boards (5-grade FL milestone).

---

## 2. Current File Status

| Component | Path | Status | Notes |
| :--- | :--- | :--- | :--- |
| Project overview | `README.md` | Done | Summarizes goals, classes, memory budget, quick start |
| Agent rules | `AGENTS.md`, `CLAUDE.md` | Done | Shared instructions for Codex / Antigravity / Claude / Cursor |
| Protocol spec | `docs/protocol.md` | Draft v0.1 | Defines Serial commands & 677-float weight order (`W1,b1,W2,b2`) |
| Sensor sanity test | `firmware/gesture_sensor_check/gesture_sensor_check.ino` | Ready to flash | Streams 6-axis IMU + LED motion indicator at `115200 baud` |
| Firmware config | `firmware/fedgesture_node/config.h` | Ready | 5 classes, 36 features (`6×6`), MLP `36->16->5` (677 params) |
| Feature extractor | `firmware/fedgesture_node/features.h` | Implemented | Linear temporal resampling + physical accel/gyro scaling |
| On-device MLP trainer | `firmware/fedgesture_node/mlp_trainer.h` | **Verified on board** | 40 epochs on 50 samples in **699 ms**, `||dW||_2=7.5324`, infer **192.4 us**, test acc **28% -> 100%** (n=25) |
| Serial weight sync | `firmware/fedgesture_node/protocol.h` | **Written (untested)** | `GET_WEIGHTS` / `SET_WEIGHTS` with checksum matching `docs/protocol.md` v0.2 |
| Main node firmware | `firmware/fedgesture_node/fedgesture_node.ino` | **Updated (v2)** | v1 verified (699 ms / 100% n=25); v2 adds 3D gravity linear-accel trigger, 180/75 pools, `CLEAR_CLASS`, `LOAD_SAMPLE` |
| Data collector | `coordinator/collect_data.py` | **Written (untested)** | Guided Serial session collector archiving 36-D features to `data/raw/` with undo |
| Dataset loader | `coordinator/load_dataset.py` | **Written (untested)** | Restores pre-recorded CSV samples into board SRAM via `LOAD_SAMPLE` (data only, no weights) for fast demo/re-runs |
| FedAvg coordinator | `coordinator/fedavg_server.py` | **Partial (TODO)** | `fedavg()` implemented; needs Serial orchestration loop |
| Live dashboard | `coordinator/live_dashboard.py` | **Skeleton (TODO)** | Real-time loss/accuracy & gesture visualization for demo |
| Offline evaluation | `experiments/eval_baselines.py`, `plot_ble_fedavg.py` | **Done (v1)** | Evaluated real User A & B datasets -> `results/tables/baseline_comparison.csv` & `results/logs/dataset_shift_analysis.md` |
| 1-page Proposal | `docs/proposal/FedGesture_Proposal.docx` & `.pdf` | Done | 1-page verified; note: TA requires **training from scratch on-device (no PC pretraining)** |
| Report assets & READMEs | `docs/report/README.md`, `evidence_log.md`, `results/README.md`, `data/README.md` | Ready | Maps all 3-page report sections to `results/logs/`, `tables/`, `figures/`; Stage 0 CSV logged |

---

## 3. Recommended Next Tasks (Parallelizable)

### Track A — Firmware & On-Device Learning (4-grade core)
1. **Flash & test `firmware/gesture_sensor_check/gesture_sensor_check.ino`**: Verify 6-axis ODR (~119 Hz) and tune motion start/end thresholds (e.g., gyro magnitude & accel delta) for clean 0.8–1.1 s gesture capture.
2. **Implement `firmware/fedgesture_node/mlp_trainer.h`**:
   - Xavier/He random init (deterministic seed), ReLU hidden layer, stable Softmax + cross-entropy loss, mini-batch SGD + Momentum + L2 weight decay, Fisher-Yates epoch shuffle.
   - Use `static` buffers for temporary training arrays (never large stack locals).
   - Implement `exportWeights()` and `importWeights()` strictly matching `docs/protocol.md`.
3. **Implement `firmware/fedgesture_node/fedgesture_node.ino` & `protocol.h`**:
   - Pre-trigger ring buffer + gesture capture -> `extractGestureFeatures()` -> store in `TRAIN` or `TEST` pool.
   - Serial command handler supporting `PING`, `CAL`, `COLLECT`, `TRAIN`, `GET_WEIGHTS`, `SET_WEIGHTS`, `EVAL`, `LIVE_ON/OFF`.
   - **Definition of Done (Track A)**: Single board trains from random weights on 50–60 captured gesture samples in < 5 s, prints decreasing loss & non-zero `||dW||_2`, and achieves strong held-out session accuracy.

### Track B — Coordinator, Dataset & Evaluation (5-grade FL & Report)
1. **Draft 1-page Proposal** in `docs/proposal/` following the EITP40 template (Overview, Task 1–3 with clear member responsibilities, Main Risks including 2nd-board fallback).
2. **Implement `coordinator/collect_data.py`**: Save session-tagged CSVs to `data/raw/` (e.g., `userA_session1.csv`). Collect 3 independent sessions per user (2 train, 1 held-out test) across different users/grip orientations.
3. **Implement `coordinator/fedavg_server.py`**: Connect to 2 Serial ports (with a single-board simulated multi-round test mode for early debugging), orchestrate `TRAIN -> GET_WEIGHTS -> fedavg() -> SET_WEIGHTS -> EVAL`, and log metrics to `results/`.
4. **Implement `experiments/eval_baselines.py` & `plot_results.py`**: Compare 1-NN, local-only (same-user & cross-user), FedAvg (+ optional 5-shot local fine-tuning), and centralized upper bound.

---

## 4. Quick Onboarding Prompt for Teammate's AI

Copy and paste this to start a new AI session on this repository:

> Read `AGENTS.md`, `docs/AI_HANDOFF.md`, and `docs/protocol.md` to sync on our EITP40 FedGesture project. Confirm your understanding of the hardware constraints, current file status, and interface contract, then tell me which track (Firmware vs Coordinator/Evaluation) we should tackle first.

---

## 5. Change Log

- **2026-12-06**: User reported `meta_timeout` and `peer_downlink_ack_failed` on successive BLE FedAvg attempts. Updated `firmware/fedgesture_ble_node/ble_fedavg.h` to read stored control replies, process any pending final chunk before validating the downlink, and distinguish a peer rejection from an ACK timeout. Both Rev1 roles compiled with ArduinoBLE 2.1.1 and Arduino Mbed OS Nano 4.6.0. The user's subsequent two-board hardware run reported `OK BLE_FEDAVG n1=1 n2=1 up_ms=4568 down_ms=4998 total_ms=10605 retries=0 bytes=5416 global_sum=28.2451`. The central success log confirms a peripheral ACK. The firmware substitutes `1` for an empty training pool, so the log does not establish that either board had trained. Next, train each board on local samples, record each board's `EVAL` before and after aggregation on its held-out session, and log the metrics together with the round timings.

- **2026-11-25**: Initialized `FedGesture` repository structure, `config.h`, `features.h`, `gesture_sensor_check.ino`, `docs/protocol.md`, `AGENTS.md`, `CLAUDE.md`, and `docs/AI_HANDOFF.md`.
- **2026-11-26**: Completed Stage 0 hardware check (~119.3 Hz ODR, 5-class axis orthogonality verified; expanded `MAX_RAW_FRAMES` to 220 for `Circle`); archived `results/logs/stage0_sensor_check.csv`; generated 1-page Proposal; moved `report_template.docx` into `docs/report/` and added Report READMEs (`docs/report/README.md`, `results/README.md`, `data/README.md`). Confirmed TA rule: **100% from-scratch on-device training (no PC pretraining)** and confirmed **2 physical boards** (1 per member). Verified v1 `fedgesture_node` on hardware (Flash 11%, SRAM 35%, 40 epochs in **699 ms**, `||dW||_2=7.5324`, infer **192.4 us**, held-out acc **28% -> 100%** n=25; logged to `stage2_odl_training.csv` & `hardware_overhead.csv`). Upgraded firmware to v2 (3D gravity linear-accel trigger fixing horizontal right-swipe blind spot, `180/75` pools, `CLEAR_CLASS`, `LOAD_SAMPLE` + `coordinator/load_dataset.py`). Next: push v2, verify on board, implement `fedavg_server.py` & `eval_baselines.py`, and collect User A/B multi-session CSVs in parallel.
