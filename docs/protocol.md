# FedGesture Device-Coordinator Communication Protocol (v0.2)

This document defines the interface between `firmware/fedgesture_node/` (Arduino C++) and `coordinator/` (Python PC Coordinator) so firmware and host software stay strictly synchronized.

## Transport Layer
- **Phase 1 (Default)**: USB Serial (`115200 baud`, newline-terminated ASCII commands + comma-separated `float32` weights with sum checksum for easy debugging and zero-loss verification).
- **Phase 2 (Optional Stretch)**: BLE GATT Service mirroring the same command/weight payload schema.

## Serial Commands (Host -> Node)

| Command | Meaning | Node Response |
| :--- | :--- | :--- |
| `PING` | Health & identity check | `OK PONG NODE=<id> PARAMS=677` |
| `STATUS` | Inspect pool counts & ODR | `STATUS NODE=<id> PARAMS=677 ODR=<hz>` + class counts |
| `CAL` | Calibrate static gyro bias (keep still 2 s) | `OK CAL odr=<hz> gbias=<x>,<y>,<z>` |
| `INIT [seed]` | Deterministic He-uniform random init from scratch (default `42`) | `OK INIT seed=<seed>` |
| `COLLECT <0..4> <TRAIN\|TEST>` | Capture 1 gesture into SRAM pool & emit 36-D features | `SAMPLE pool=<p> class=<c> count=<n> dur=<ms> frames=<f> feat=<36 floats>` + `OK SAMPLE class=<c> count=<n>` |
| `STREAM <0..4> <TRAIN\|TEST>` | Continuously capture gestures until `STOP` | Same `SAMPLE` + `OK SAMPLE` per gesture |
| `STOP` | Stop `STREAM` or `LIVE_ON` | `OK STOP` |
| `UNDO <TRAIN\|TEST>` | Remove last captured sample from pool | `OK UNDO pool=<p> count=<n>` |
| `CLEAR <TRAIN\|TEST\|ALL>` | Reset sample pool(s) | `OK CLEAR pool=<p>` |
| `CLEAR_CLASS <0..4> <TRAIN\|TEST>` | Delete only samples of one class from pool (keeps other classes) | `OK CLEAR_CLASS pool=<p> class=<c> removed=<r> remaining=<n>` |
| `LOAD_SAMPLE <0..4> <TRAIN\|TEST>` | Restore one pre-recorded 36-D sample from host CSV into SRAM (data only, no weights) | `READY_SAMPLE` -> host sends 36 comma-separated floats -> `OK LOAD_SAMPLE pool=<p> class=<c> count=<n>` |
| `TRAIN [epochs] [lr]` | Run local mini-batch SGD+Momentum on-device (default `40 0.05`) | `EPOCH <e>/<E> loss=<l> acc=<a>` ... `OK TRAIN ms=<t> dw=<norm> n=<n_train> loss=<l> acc=<a>` |
| `EVAL` | Evaluate current model on local `TEST` pool | `OK EVAL acc=<pct> macro_f1=<f1> far=<pct> infer_us=<us> n=<n_test> cm=<25 ints>` |
| `LIVE_ON` / `LIVE_OFF` | Toggle real-time gesture prediction stream | `PRED class=<c> name=<name> conf=<pct> infer_us=<us> probs=<5 floats>` |
| `GET_WEIGHTS` | Export flattened `float32` weights (`W1, b1, W2, b2`) + `n_train` | `WEIGHTS_BEGIN n=<n_train> len=677` -> 43 lines (16 floats/line) -> `WEIGHTS_END sum=<checksum>` |
| `SET_WEIGHTS` | Load aggregated global `float32` weights from coordinator | `READY_WEIGHTS` -> host sends 677 floats -> `OK SET_WEIGHTS len=677 sum=<checksum>` |
| `WEIGHT_SUM` | *(BLE node)* Print weighted checksum of current local model | `OK WEIGHT_SUM sum=<checksum>` |
| `BLE_SERVE` | *(BLE Board 2 / Peripheral)* Advertise and wait for 1 BLE FedAvg sync | `OK BLE_SERVE updated=1 ms=<t> bytes_tx=2708 bytes_rx=2708 new_sum=<checksum>` |
| `BLE_FEDAVG` | *(BLE Board 1 / Central)* Pull Board 2 via BLE, run on-MCU FedAvg, push global weights back | `OK BLE_FEDAVG n1=<n1> n2=<n2> up_ms=<u> down_ms=<d> total_ms=<t> retries=<r> bytes=5416 global_sum=<checksum>` |
| `BLE_WORKER [R] [E] [lr] [seed]` | *(BLE Board 2)* Autonomous multi-round BLE FL loop (default `5 10 0.05 42`) | Per-round `FED_ROUND r=<r> ...` + `OK FED_DONE role=WORKER ...` |
| `BLE_MASTER [R] [E] [lr] [seed]` | *(BLE Board 1)* Autonomous multi-round BLE FL loop with auto-retry | Per-round `FED_ROUND r=<r> ...` + `OK FED_DONE role=MASTER ...` |
| `WEIGHT_SUM` | Print checksum of current on-device weights | `OK WEIGHT_SUM sum=<checksum>` |
| `BLE_SERVE` *(Board 2)* | Advertise & complete 1 wireless BLE FedAvg exchange with Board 1 | `OK BLE_SERVE updated=1 ms=<t> bytes_tx=2708 bytes_rx=2708 new_sum=<checksum>` |
| `BLE_FEDAVG` *(Board 1)* | Scan Board 2, pull 2.71 KB over BLE, run on-MCU FedAvg, push back | `OK BLE_FEDAVG n1=<n1> n2=<n2> up_ms=<t1> down_ms=<t2> total_ms=<t> retries=<r> bytes=5416 global_sum=<checksum>` |
| `BLE_WORKER [R] [E] [lr] [seed]` *(Board 2)* | Auto multi-round BLE FL (`INIT -> [TRAIN -> EVAL -> BLE_SERVE -> EVAL] x R`) | `FED_ROUND r=<0..R> ...` -> `OK FED_DONE ...` |
| `BLE_MASTER [R] [E] [lr] [seed]` *(Board 1)* | Auto multi-round BLE FL (`INIT -> [TRAIN -> EVAL -> BLE_FEDAVG -> EVAL] x R`) | `FED_ROUND r=<0..R> ...` -> `OK FED_DONE ...` |

## Weight Vector Layout (677 float32 = 2,708 bytes)
1. `W1[16][36]` (576 floats, row-major)
2. `b1[16]` (16 floats)
3. `W2[5][16]` (80 floats, row-major)
4. `b2[5]` (5 floats)

## FedAvg Aggregation Rule (Coordinator)
For $K$ participating boards with local training sample counts $n_k$ and weights $\mathbf{w}_k^{(r)}$:
$$\mathbf{w}_{\text{global}}^{(r+1)} = \frac{\sum_{k=1}^{K} n_k \mathbf{w}_k^{(r)}}{\sum_{k=1}^{K} n_k}$$
