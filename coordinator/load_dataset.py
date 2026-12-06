"""
FedGesture Dataset Loader (Restore Pre-Recorded Local CSV Samples to Board SRAM)

Loads previously recorded 36-D gesture feature CSVs (collected via collect_data.py)
back into an Arduino board's on-device SRAM (TRAIN or TEST pool) over USB Serial.

Why this exists:
  Arduino Nano 33 BLE Sense loses SRAM contents on power-off. This script acts as
  non-volatile local storage so pre-recorded user datasets can be restored in ~2 s
  before running 100% ON-DEVICE from-scratch training (INIT -> TRAIN) during
  experiments or live demonstrations.

IMPORTANT:
  This script ONLY loads feature samples (never model weights). Model weights are
  always initialized randomly and trained directly on the Arduino microcontroller.

Usage:
    python coordinator/load_dataset.py --port COM5 --pool TRAIN --clear --csv data/raw/userA_board1_session1_train.csv
    python coordinator/load_dataset.py --port COM5 --pool TEST  --clear --csv data/raw/userA_board1_session3_test.csv
"""

import argparse
import csv
import os
import sys
import time
from typing import List, Tuple

try:
    import serial
except ImportError:
    print("ERROR: pyserial is not installed. Run: pip install -r requirements.txt")
    sys.exit(1)

NUM_FEATS = 36


def send_cmd(ser: serial.Serial, cmd: str) -> None:
    ser.write((cmd.strip() + "\n").encode("utf-8"))
    ser.flush()


def wait_for_prefix(ser: serial.Serial, prefixes, timeout: float = 5.0):
    deadline = time.time() + timeout
    lines = []
    while time.time() < deadline:
        raw = ser.readline().decode("utf-8", errors="ignore").strip()
        if not raw:
            continue
        lines.append(raw)
        if any(raw.startswith(p) for p in prefixes):
            return raw, lines
    return None, lines


def read_csv_samples(csv_paths: List[str]) -> List[Tuple[int, List[float]]]:
    samples: List[Tuple[int, List[float]]] = []
    feat_cols = [f"f{i}" for i in range(NUM_FEATS)]
    for path in csv_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if "class_id" not in (reader.fieldnames or []):
                raise ValueError(f"{path} missing required column 'class_id'")
            for col in feat_cols:
                if col not in (reader.fieldnames or []):
                    raise ValueError(f"{path} missing required feature column '{col}'")
            for row in reader:
                cls_id = int(row["class_id"])
                feats = [float(row[c]) for c in feat_cols]
                samples.append((cls_id, feats))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Load pre-recorded gesture CSV samples into Arduino SRAM.")
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM5 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--pool", choices=["TRAIN", "TEST"], required=True, help="Target SRAM pool on board")
    parser.add_argument("--csv", nargs="+", required=True, help="One or more CSV files produced by collect_data.py")
    parser.add_argument("--clear", action="store_true", help="Clear target pool before loading")
    parser.add_argument("--init-seed", type=int, default=None, help="Optional: also run INIT <seed> after loading")
    args = parser.parse_args()

    samples = read_csv_samples(args.csv)
    if not samples:
        print("No samples found in provided CSV file(s).")
        sys.exit(1)

    print(f"Loaded {len(samples)} samples from {len(args.csv)} CSV file(s).")
    print(f"Connecting to {args.port} @ {args.baud} baud...")

    ser = serial.Serial(args.port, args.baud, timeout=0.25)
    time.sleep(1.5)
    ser.reset_input_buffer()

    try:
        send_cmd(ser, "PING")
        pong, _ = wait_for_prefix(ser, ["OK PONG"], timeout=5.0)
        if not pong:
            print("ERROR: Board did not reply to PING. Close Arduino Serial Monitor and try again.")
            sys.exit(1)
        print(f"Connected: {pong}")

        if args.clear:
            send_cmd(ser, f"CLEAR {args.pool}")
            clr, _ = wait_for_prefix(ser, ["OK CLEAR", "ERR"], timeout=3.0)
            print(f"Clear: {clr}")

        t0 = time.time()
        loaded = 0
        for idx, (cls_id, feats) in enumerate(samples, start=1):
            ok = False
            for attempt in range(1, 4):
                ser.reset_input_buffer()
                send_cmd(ser, f"LOAD_SAMPLE {cls_id} {args.pool}")
                ready, _ = wait_for_prefix(ser, ["READY_SAMPLE", "ERR"], timeout=3.0)
                if not ready or ready.startswith("ERR"):
                    time.sleep(0.5)
                    continue

                # Chunked write (~55 B/chunk) prevents Mbed OS 256 B USB-CDC RX buffer overflow
                for start in range(0, NUM_FEATS, 6):
                    part = ",".join(f"{v:.5f}" for v in feats[start:start + 6])
                    sep = "\n" if (start + 6 >= NUM_FEATS) else ","
                    ser.write((part + sep).encode("utf-8"))
                    ser.flush()
                    time.sleep(0.008)

                ack, _ = wait_for_prefix(ser, ["OK LOAD_SAMPLE", "ERR"], timeout=6.0)
                if ack and ack.startswith("OK LOAD_SAMPLE"):
                    ok = True
                    loaded += 1
                    break
                print(f"  Sample {idx} retry {attempt}/3 (got: {ack})")
                time.sleep(1.0)
                ser.reset_input_buffer()

            if not ok:
                print(f"\nFailed on sample {idx}/{len(samples)} after retries.")
                break
            if loaded % 25 == 0 or loaded == len(samples):
                print(f"  Progress: {loaded}/{len(samples)} samples loaded...")

        elapsed = time.time() - t0
        print(f"Done: {loaded}/{len(samples)} samples loaded into [{args.pool}] in {elapsed:.2f} s.")

        if args.init_seed is not None:
            send_cmd(ser, f"INIT {args.init_seed}")
            init_resp, _ = wait_for_prefix(ser, ["OK INIT"], timeout=3.0)
            print(f"Random Init: {init_resp}")

        send_cmd(ser, "STATUS")
        time.sleep(0.25)
        while ser.in_waiting > 0:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(f"  {line}")

        print("\n[Reminder] Data only was loaded (no model weights). Run INIT & TRAIN on-device to train from scratch.")
    finally:
        ser.close()


if __name__ == "__main__":
    main()
