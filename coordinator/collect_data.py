"""
FedGesture Guided Session Data Collector (USB Serial)

Connects to an Arduino running firmware/fedgesture_node/fedgesture_node.ino,
guides the user through collecting balanced gesture samples into the board's
on-device SRAM (TRAIN or TEST pool), AND archives the 36-D extracted features
to an immutable session CSV under data/raw/ for reproducible report figures
and offline baseline comparisons (1-NN, centralized upper bound).

Note: Board models train 100% ON-DEVICE from random weights; this CSV is never
used to pretrain board weights.

Usage:
    python coordinator/collect_data.py --port COM3 --user userA --session 1 --pool TRAIN --per-class 12
    python coordinator/collect_data.py --port COM3 --user userA --session 3 --pool TEST --per-class 8
"""

import argparse
import csv
import math
import os
import re
import sys
import time
from datetime import datetime

try:
    import serial
except ImportError:
    print("ERROR: pyserial is not installed. Run: pip install -r requirements.txt")
    sys.exit(1)

CLASS_NAMES = [
    "Swipe_Left",
    "Swipe_Right",
    "Circle",
    "Flip_Shake",
    "Idle_Disturb",
]

SAMPLE_RE = re.compile(
    r"^SAMPLE\s+pool=(\w+)\s+class=(\d+)\s+count=(\d+)\s+dur=(\d+)\s+frames=(\d+)\s+feat=(.+)$"
)


def send_cmd(ser: serial.Serial, cmd: str) -> None:
    ser.write((cmd.strip() + "\n").encode("utf-8"))
    ser.flush()


def wait_for_prefix(ser: serial.Serial, prefixes, timeout: float = 10.0):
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


def start_capture(ser: serial.Serial, class_id: int, pool: str,
                  prompt: str, reset_seconds: float) -> bool:
    print(f"  {prompt} — return to the starting position ({reset_seconds:g} s)...", flush=True)
    time.sleep(reset_seconds)
    send_cmd(ser, f"COLLECT {class_id} {pool}")
    ready, _ = wait_for_prefix(ser, ["READY_CAPTURE", "ERR"], timeout=3.0)
    if not ready or ready.startswith("ERR"):
        print(f"  Board error: {ready or 'no READY_CAPTURE reply'}")
        return False
    print("  Go! Perform the gesture now.", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect labeled 6-axis IMU gesture sessions via USB Serial.")
    parser.add_argument("--port", required=True, help="Serial port (e.g., COM3 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--user", required=True, help="User ID (e.g., userA, userB, userC_unseen)")
    parser.add_argument("--board", default="board1", help="Board identifier (e.g., board1, board2)")
    parser.add_argument("--session", type=int, required=True, help="Independent session index (e.g., 1, 2, 3)")
    parser.add_argument("--pool", choices=["TRAIN", "TEST"], default="TRAIN", help="On-device SRAM pool target")
    parser.add_argument("--per-class", type=int, default=10, help="Samples to collect per class")
    parser.add_argument("--reset-seconds", type=float, default=3.0,
                        help="Seconds to return to the starting position before each capture (default: 2)")
    raw_data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw")
    parser.add_argument("--out-dir", default=raw_data_dir,
                        help="Output directory for CSV archive (default: repository data/raw)")
    args = parser.parse_args()
    if not math.isfinite(args.reset_seconds) or args.reset_seconds <= 0:
        parser.error("--reset-seconds must be a positive, finite number")

    os.makedirs(args.out_dir, exist_ok=True)
    csv_name = f"{args.user}_{args.board}_session{args.session}_{args.pool.lower()}.csv"
    csv_path = os.path.join(args.out_dir, csv_name)
    if os.path.exists(csv_path):
        ts = datetime.now().strftime("%H%M%S")
        csv_name = f"{args.user}_{args.board}_session{args.session}_{args.pool.lower()}_{ts}.csv"
        csv_path = os.path.join(args.out_dir, csv_name)

    print(f"Connecting to {args.port} @ {args.baud} baud...")
    ser = serial.Serial(args.port, args.baud, timeout=0.25)
    time.sleep(1.5)
    ser.reset_input_buffer()

    send_cmd(ser, "PING")
    resp, _ = wait_for_prefix(ser, ["OK PONG"], timeout=5.0)
    if not resp:
        print("ERROR: Board did not reply to PING. Make sure fedgesture_node.ino is flashed and Serial Monitor is closed.")
        ser.close()
        sys.exit(1)
    print(f"Connected: {resp}")

    ans = input("Recalibrate gyro bias now? Keep board still 2s [y/N]: ").strip().lower()
    if ans == "y":
        send_cmd(ser, "CAL")
        cal_resp, _ = wait_for_prefix(ser, ["OK CAL"], timeout=8.0)
        print(f"Calibration: {cal_resp}")

    rows = []
    header = [
        "timestamp", "user", "board", "session", "pool",
        "class_id", "class_name", "dur_ms", "frames"
    ] + [f"f{i}" for i in range(36)]

    try:
        for cls_id, cls_name in enumerate(CLASS_NAMES):
            print("\n" + "=" * 56)
            print(f"Class {cls_id}: {cls_name} — target {args.per_class} samples -> [{args.pool}]")
            print("Press Enter to start this class (or type 'skip' to skip)...")
            if input().strip().lower() == "skip":
                continue

            collected = 0
            while collected < args.per_class:
                prompt = f"[{cls_name}] Sample {collected + 1}/{args.per_class}"
                if not start_capture(ser, cls_id, args.pool, prompt, args.reset_seconds):
                    break

                sample_line = None
                while True:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    if line.startswith("SAMPLE "):
                        sample_line = line
                    elif line.startswith("OK SAMPLE"):
                        break
                    elif line.startswith("ERR "):
                        print(f"\n  Board error: {line}")
                        sample_line = None
                        break

                if not sample_line:
                    break

                m = SAMPLE_RE.match(sample_line)
                if not m:
                    print(f"\n  Warning: could not parse line: {sample_line}")
                    continue

                pool_name, c_str, cnt_str, dur_str, frames_str, feat_str = m.groups()
                feats = [float(x) for x in feat_str.split(",")]
                if len(feats) != 36:
                    print(f"\n  Warning: expected 36 features, got {len(feats)}")
                    continue

                print(f"  Captured (dur={dur_str}ms, frames={frames_str}, pool_total={cnt_str})")

                # Quick optional undo prompt via single key (Enter = accept, u = undo)
                # Keep workflow brisk: auto-accept unless user asks for verify mode
                rows.append([
                    datetime.now().isoformat(timespec="seconds"),
                    args.user, args.board, args.session, pool_name,
                    int(c_str), cls_name, int(dur_str), int(frames_str)
                ] + feats)
                collected += 1

            # Allow undoing last mistake at end of class if needed
            while collected > 0:
                fix = input(f"  Finished {cls_name} ({collected} samples). Press Enter to continue, or 'u' to undo last & re-record: ").strip().lower()
                if fix == "u":
                    send_cmd(ser, f"UNDO {args.pool}")
                    undo_resp, _ = wait_for_prefix(ser, ["OK UNDO"], timeout=3.0)
                    rows.pop()
                    collected -= 1
                    print(f"  Undone ({undo_resp}).")
                    prompt = f"[{cls_name}] Re-record sample {collected + 1}"
                    if not start_capture(ser, cls_id, args.pool, prompt, args.reset_seconds):
                        break
                    sample_line = None
                    while True:
                        line = ser.readline().decode("utf-8", errors="ignore").strip()
                        if line.startswith("SAMPLE "):
                            sample_line = line
                        elif line.startswith("OK SAMPLE"):
                            break
                    if sample_line:
                        m = SAMPLE_RE.match(sample_line)
                        if m:
                            pool_name, c_str, cnt_str, dur_str, frames_str, feat_str = m.groups()
                            feats = [float(x) for x in feat_str.split(",")]
                            rows.append([
                                datetime.now().isoformat(timespec="seconds"),
                                args.user, args.board, args.session, pool_name,
                                int(c_str), cls_name, int(dur_str), int(frames_str)
                            ] + feats)
                            collected += 1
                            print(f"  Re-captured (dur={dur_str}ms, frames={frames_str})")
                else:
                    break

    finally:
        send_cmd(ser, "STOP")
        ser.close()

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        print(f"\nSaved {len(rows)} samples to: {csv_path}")
        print("[Report Tip] Keep this CSV immutable for Task 1 (Data Collection) and Task 3 (Offline Baselines).")
    else:
        print("\nNo samples recorded.")


if __name__ == "__main__":
    main()
