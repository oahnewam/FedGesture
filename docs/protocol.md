# FedGesture Device-Coordinator Communication Protocol (Draft v0.1)

This document defines the interface between `firmware/fedgesture_node/` (Arduino C++) and `coordinator/` (Python PC Coordinator) so firmware and host software can be developed in parallel.

## Transport Layer
- **Phase 1 (Default)**: USB Serial (`115200 baud`, newline-terminated ASCII commands + CSV/Base64 or hex-encoded float32 weights for easy debugging).
- **Phase 2 (Optional Stretch)**: BLE GATT Service mirroring the same command/weight payload schema.

## Serial Commands (Host -> Node)

| Command | Meaning | Node Response |
| :--- | :--- | :--- |
| `PING` | Health & identity check | `OK PONG NODE=<id> PARAMS=677` |
| `CAL` | Calibrate static IMU bias (keep still 2 s) | `OK CAL` |
| `COLLECT <class_id> <pool>` | Capture one gesture into `TRAIN` or `TEST` pool | `OK SAMPLE class=<c> count=<n>` |
| `TRAIN <epochs> <lr>` | Run local SGD+Momentum on-device | `EPOCH <e> loss=<l> acc=<a>` ... `OK TRAIN ms=<t> dw=<norm> n=<n_train>` |
| `GET_WEIGHTS` | Export flattened `float32` weights (`W1, b1, W2, b2`) + `n_train` | `WEIGHTS_BEGIN n=<n_train> len=677` -> payload -> `WEIGHTS_END` |
| `SET_WEIGHTS` | Load aggregated global `float32` weights from coordinator | `OK SET_WEIGHTS` |
| `EVAL` | Evaluate current model on local `TEST` pool | `OK EVAL acc=<a> cm=<25 ints>` |
| `LIVE_ON` / `LIVE_OFF` | Toggle real-time gesture prediction stream | `PRED class=<c> conf=<p>` |

## Weight Vector Layout (677 float32 = 2,708 bytes)
1. `W1[16][36]` (576 floats, row-major)
2. `b1[16]` (16 floats)
3. `W2[5][16]` (80 floats, row-major)
4. `b2[5]` (5 floats)

## FedAvg Aggregation Rule (Coordinator)
For $K$ participating boards with local training sample counts $n_k$ and weights $\mathbf{w}_k^{(r)}$:
$$\mathbf{w}_{\text{global}}^{(r+1)} = \frac{\sum_{k=1}^{K} n_k \mathbf{w}_k^{(r)}}{\sum_{k=1}^{K} n_k}$$
