"""
FedGesture BLE Federated Learning Console (Per-PC Runner & Report Logger)

Designed for the 2-PC + 2-Board pure edge BLE Federated Learning setup:
  - PC 1 runs this script connected to Board 1 (BLE Central / MASTER).
  - PC 2 runs this script connected to Board 2 (BLE Peripheral / WORKER).
  - The two PCs NEVER communicate with each other and NEVER train models.
  - All 677 model weights (2,708 bytes) and sample counts are exchanged wirelessly
    over BLE directly between Board 1 and Board 2, and FedAvg runs ON Board 1's MCU.

What this script automates on each PC:
  1. Optionally loads the local user's pre-recorded TRAIN & TEST CSVs into that
     board's SRAM (data only, zero weights).
  2. Optionally runs a local-only baseline first (for direct comparison in Report).
  3. Triggers multi-round automated BLE Federated Learning (BLE_MASTER / BLE_WORKER).
  4. Parses every round's on-device metrics (pre/post acc, macro-F1, FAR, train_ms,
     BLE uplink/downlink latency, checksum) and saves a clean CSV under results/logs/
     ready for Report Task 2 & Task 3 figures.

Usage:
  # PC 2 (Board 2, WORKER — start first or within 30s of PC 1):
  python coordinator/ble_fed_console.py --port COM4 --role worker --rounds 5 --epochs 10 \
      --train-csv data/raw/userB_board2_train.csv --test-csv data/raw/userB_board2_test.csv

  # PC 1 (Board 1, MASTER):
  python coordinator/ble_fed_console.py --port COM5 --role master --rounds 5 --epochs 10 \
      --train-csv data/raw/userA_board1_train.csv --test-csv data/raw/userA_board1_test.csv

  # Interactive mode (no arguments needed):
  python coordinator/ble_fed_console.py
"""

import argparse
import csv
import os
import re
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    print("ERROR: pyserial is not installed. Run: pip install pyserial")
    sys.exit(1)

NUM_FEATS = 36

FED_ROUND_RE = re.compile(
    r"^FED_ROUND\s+r=(\d+)\s+role=(\w+)\s+pre_acc=([-\d.]+)\s+post_acc=([-\d.]+)\s+"
    r"post_f1=([-\d.]+)\s+post_far=([-\d.]+)\s+train_ms=(\d+)\s+dw=([-\d.]+)\s+"
    r"loss=([-\d.]+)\s+sum=([-\d.]+)$"
)
BLE_MASTER_OK_RE = re.compile(
    r"^OK BLE_FEDAVG\s+n1=(\d+)\s+n2=(\d+)\s+up_ms=(\d+)\s+down_ms=(\d+)\s+"
    r"total_ms=(\d+)\s+retries=(\d+)\s+bytes=(\d+)\s+global_sum=([-\d.]+)$"
)
BLE_WORKER_OK_RE = re.compile(
    r"^OK BLE_SERVE\s+updated=(\d+)\s+ms=(\d+)\s+bytes_tx=(\d+)\s+bytes_rx=(\d+)\s+new_sum=([-\d.]+)$"
)


def send_cmd(ser: serial.Serial, cmd: str) -> None:
    ser.write((cmd.strip() + "\n").encode("utf-8"))
    ser.flush()


def wait_for_prefix(ser: serial.Serial, prefixes: List[str], timeout: float = 8.0) -> Tuple[Optional[str], List[str]]:
    deadline = time.time() + timeout
    lines: List[str] = []
    while time.time() < deadline:
        raw = ser.readline().decode("utf-8", errors="ignore").strip()
        if not raw:
            continue
        lines.append(raw)
        if any(raw.startswith(p) for p in prefixes):
            return raw, lines
    return None, lines


def choose_port_interactive() -> str:
    ports = list(list_ports.comports())
    if not ports:
        return input("未检测到串口，请手动输入 COM 口（如 COM5）: ").strip()
    print("\n检测到以下可用串口：")
    default_idx = 0
    for idx, p in enumerate(ports):
        mark = ""
        if any(k in (p.description or "").lower() for k in ("arduino", "nano", "usb serial")):
            default_idx = idx
            mark = "  <-- 推荐"
        print(f"  [{idx}] {p.device} — {p.description}{mark}")
    c = input(f"请选择序号或输入端口名 [默认 {ports[default_idx].device}]: ").strip()
    if not c:
        return ports[default_idx].device
    if c.isdigit() and 0 <= int(c) < len(ports):
        return ports[int(c)].device
    return c


def load_csv_into_pool(ser: serial.Serial, csv_paths: List[str], pool: str) -> int:
    feat_cols = [f"f{i}" for i in range(NUM_FEATS)]
    samples: List[Tuple[int, List[float]]] = []
    for path in csv_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                samples.append((int(row["class_id"]), [float(row[c]) for c in feat_cols]))

    send_cmd(ser, f"CLEAR {pool}")
    wait_for_prefix(ser, ["OK CLEAR", "ERR"], timeout=3.0)

    loaded = 0
    t0 = time.time()
    for idx, (cls_id, feats) in enumerate(samples, start=1):
        send_cmd(ser, f"LOAD_SAMPLE {cls_id} {pool}")
        ready, _ = wait_for_prefix(ser, ["READY_SAMPLE", "ERR"], timeout=3.0)
        if not ready or ready.startswith("ERR"):
            print(f"  [Stop] sample {idx}: {ready}")
            break
        ser.write((",".join(f"{v:.5f}" for v in feats) + "\n").encode("utf-8"))
        ser.flush()
        ack, _ = wait_for_prefix(ser, ["OK LOAD_SAMPLE", "ERR"], timeout=5.0)
        if not ack or ack.startswith("ERR"):
            print(f"  [Fail] sample {idx}: {ack}")
            break
        loaded += 1
    print(f"  Loaded {loaded}/{len(samples)} samples into [{pool}] in {time.time() - t0:.2f} s.")
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="FedGesture Per-PC BLE Federated Learning Runner & Logger")
    parser.add_argument("--port", default=None, help="Serial port of this PC's Arduino board")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--role", choices=["master", "worker"], default=None,
                        help="master = Board 1 (BLE Central), worker = Board 2 (BLE Peripheral)")
    parser.add_argument("--rounds", type=int, default=5, help="Number of BLE FedAvg rounds (default: 5)")
    parser.add_argument("--epochs", type=int, default=10, help="Local epochs per round (default: 10)")
    parser.add_argument("--lr", type=float, default=0.05, help="Local learning rate (default: 0.05)")
    parser.add_argument("--seed", type=int, default=42, help="Shared random init seed (default: 42)")
    parser.add_argument("--train-csv", nargs="+", default=None, help="Optional local TRAIN CSV(s) to load first")
    parser.add_argument("--test-csv", nargs="+", default=None, help="Optional local TEST CSV(s) to load first")
    parser.add_argument("--out-dir", default=os.path.join("results", "logs"), help="Directory to save round log CSV")
    args = parser.parse_args()

    print("==================================================================")
    print("  FedGesture — Board-to-Board BLE Federated Learning Console")
    print("  (Close Arduino Serial Monitor before running!)")
    print("==================================================================")

    port = args.port or choose_port_interactive()
    if args.role is None:
        r_in = input("本机连接的是哪块板？[1]=Board 1 (MASTER/Central)  [2]=Board 2 (WORKER/Peripheral): ").strip()
        args.role = "worker" if r_in == "2" else "master"

    ser = serial.Serial(port, args.baud, timeout=0.2)
    time.sleep(1.5)
    ser.reset_input_buffer()

    round_records: List[Dict[str, object]] = []
    latest_ble_stats: Dict[str, object] = {}

    try:
        send_cmd(ser, "PING")
        pong, _ = wait_for_prefix(ser, ["OK PONG"], timeout=5.0)
        if not pong:
            print("ERROR: Board did not reply to PING. Make sure fedgesture_ble_node.ino is flashed.")
            sys.exit(1)
        print(f"Connected: {pong}")

        if args.train_csv:
            print("Loading local TRAIN CSV(s) into board SRAM (data only)...")
            load_csv_into_pool(ser, args.train_csv, "TRAIN")
        if args.test_csv:
            print("Loading local TEST CSV(s) into board SRAM (data only)...")
            load_csv_into_pool(ser, args.test_csv, "TEST")

        send_cmd(ser, "STATUS")
        time.sleep(0.3)
        while ser.in_waiting > 0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(f"  {line}")

        cmd_name = "BLE_MASTER" if args.role == "master" else "BLE_WORKER"
        fl_cmd = f"{cmd_name} {args.rounds} {args.epochs} {args.lr} {args.seed}"
        print(f"\nReady to run:  {fl_cmd}")
        if args.role == "worker":
            print("建议先在本机 (WORKER) 按回车启动，再在另一台电脑 (MASTER) 按回车启动。")
        else:
            print("请确认另一台电脑 (WORKER) 已启动或即将在几秒内启动，然后按回车开始！")
        input("按 [Enter] 启动多轮纯 BLE 无线联邦学习...")

        send_cmd(ser, fl_cmd)
        print("\n--- Live On-Device & BLE FL Output ---")
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw:
                continue
            print(f"  {raw}")

            m_master = BLE_MASTER_OK_RE.match(raw)
            if m_master:
                n1, n2, up_ms, down_ms, tot_ms, retries, nbytes, gsum = m_master.groups()
                latest_ble_stats = {
                    "n1": int(n1), "n2": int(n2),
                    "ble_up_ms": int(up_ms), "ble_down_ms": int(down_ms),
                    "ble_total_ms": int(tot_ms), "ble_retries": int(retries),
                    "ble_bytes_roundtrip": int(nbytes),
                }
                continue

            m_worker = BLE_WORKER_OK_RE.match(raw)
            if m_worker:
                upd, ms, tx_b, rx_b, nsum = m_worker.groups()
                latest_ble_stats = {
                    "n1": "", "n2": "",
                    "ble_up_ms": "", "ble_down_ms": "",
                    "ble_total_ms": int(ms), "ble_retries": "",
                    "ble_bytes_roundtrip": int(tx_b) + int(rx_b),
                }
                continue

            m_round = FED_ROUND_RE.match(raw)
            if m_round:
                r_idx, role_s, pre_acc, post_acc, post_f1, post_far, train_ms, dw, loss, wsum = m_round.groups()
                rec: Dict[str, object] = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "round": int(r_idx),
                    "role": role_s,
                    "pre_agg_acc_pct": float(pre_acc),
                    "post_agg_acc_pct": float(post_acc),
                    "post_agg_macro_f1": float(post_f1),
                    "post_agg_far_pct": float(post_far),
                    "train_ms": int(train_ms),
                    "delta_w_norm": float(dw),
                    "train_loss": float(loss),
                    "weight_checksum": float(wsum),
                    "n1": latest_ble_stats.get("n1", ""),
                    "n2": latest_ble_stats.get("n2", ""),
                    "ble_up_ms": latest_ble_stats.get("ble_up_ms", ""),
                    "ble_down_ms": latest_ble_stats.get("ble_down_ms", ""),
                    "ble_total_ms": latest_ble_stats.get("ble_total_ms", ""),
                    "ble_retries": latest_ble_stats.get("ble_retries", ""),
                    "ble_bytes_roundtrip": latest_ble_stats.get("ble_bytes_roundtrip", ""),
                }
                round_records.append(rec)
                latest_ble_stats = {}
                continue

            if raw.startswith("OK FED_DONE") or raw.startswith("ERR FED_ABORTED") or raw.startswith("ERR AUTO_BLE_FL"):
                break

        if round_records:
            os.makedirs(args.out_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_csv = os.path.join(args.out_dir, f"stage3_ble_fedavg_{args.role}_{ts}.csv")
            fieldnames = list(round_records[0].keys())
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(round_records)
            print(f"\n[Saved] BLE FL round metrics -> {out_csv}")
            print("[Report Tip] Keep this CSV for Task 2 (BLE latency) & Task 3 (FedAvg convergence plot)!")

        live_ans = input("\n是否立刻开启 LIVE_ON 实时挥手体验融合后的共享模型？[y/N]: ").strip().lower()
        if live_ans == "y":
            send_cmd(ser, "LIVE_ON")
            print("已开启实时手势识别（按 Ctrl+C 退出）...")
            while True:
                raw = ser.readline().decode("utf-8", errors="ignore").strip()
                if raw:
                    print(f"  {raw}")

    except KeyboardInterrupt:
        print("\n[Stopped by user]")
    finally:
        send_cmd(ser, "STOP")
        ser.close()


if __name__ == "__main__":
    main()
