"""
FedGesture Automated Board-to-Board BLE Federated Learning Runner

Orchestrates multi-round Federated Learning (FedAvg) where ALL gradient updates
run on-device in C++ and ALL model weight exchanges (677 float32 = 2,708 B/way)
run wirelessly over Board-to-Board BLE (firmware/fedgesture_ble_node).

The PC NEVER trains any model and NEVER relays weights in this runner; USB Serial
is used solely to trigger rounds (INIT / TRAIN / BLE_SERVE / BLE_FEDAVG / EVAL),
optionally restore pre-recorded local CSV datasets to each board's SRAM, and log
structured metrics for the Final Report (results/logs/stage3_ble_fedavg_*.csv).

Supports TWO deployment topologies:
  1) Two separate PCs (1 board per PC):
       PC 2 (Board 2, Peripheral):
         python coordinator/ble_fedavg_runner.py --role peripheral --port COM4 --rounds 5 --local-epochs 10 ^
             --train-csv data/raw/userB_board2_train.csv --test-csv data/raw/userB_board2_test.csv
       PC 1 (Board 1, Central / Aggregator):
         python coordinator/ble_fedavg_runner.py --role central --port COM5 --rounds 10 --local-epochs 10 ^
             --train-csv data/raw/userA_twoclass_train.csv --test-csv data/raw/user_board_test.csv

  2) One PC connected to both boards simultaneously (still uses TRUE BLE for weight sync!):
       python coordinator/ble_fedavg_runner.py --role both --central-port COM5 --peripheral-port COM4 ^
           --rounds 5 --local-epochs 10 ^
           --central-train data/raw/userA_board1_train.csv --central-test data/raw/userA_board1_test.csv ^
           --peripheral-train data/raw/userB_board2_train.csv --peripheral-test data/raw/userB_board2_test.csv

  Add --skip-load if datasets are already loaded in each board's SRAM.
  Add --cross-test-csv <other_user_test.csv> to also benchmark cross-user accuracy before & after FL!
"""

import argparse
import csv
import json
import os
import re
import sys
import threading
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

try:
    import serial
except ImportError:
    print("ERROR: pyserial is not installed. Run: pip install pyserial")
    sys.exit(1)

NUM_FEATS = 36

RE_TRAIN = re.compile(
    r"^OK TRAIN ms=(\d+) dw=([-\d.]+) n=(\d+) loss=([-\d.]+) acc=([-\d.]+)"
)
RE_EPOCH = re.compile(r"^EPOCH (\d+)/(\d+) loss=([-\d.]+) acc=([-\d.]+)$")
RE_EVAL = re.compile(
    r"^OK EVAL acc=([-\d.]+) macro_f1=([-\d.]+) far=([-\d.]+) infer_us=([-\d.]+) n=(\d+) cm=([\d,]+)"
)
RE_BLE_FEDAVG = re.compile(
    r"^OK BLE_FEDAVG n1=(\d+) n2=(\d+) up_ms=(\d+) down_ms=(\d+) total_ms=(\d+) retries=(\d+) bytes=(\d+) global_sum=([-\d.]+)"
)
RE_BLE_SERVE = re.compile(
    r"^OK BLE_SERVE updated=(\d+) ms=(\d+) bytes_tx=(\d+) bytes_rx=(\d+) new_sum=([-\d.]+)"
)

LOG_HEADER = [
    "timestamp", "round", "role", "node_port", "n_train",
    "train_ms", "train_loss", "train_acc_pct", "delta_w_norm",
    "pre_eval_acc_pct", "pre_eval_f1", "pre_eval_far_pct",
    "ble_ok", "ble_up_ms", "ble_down_ms", "ble_total_ms", "ble_retries", "ble_bytes", "global_sum",
    "post_eval_acc_pct", "post_eval_f1", "post_eval_far_pct", "infer_us", "n_test", "post_cm",
    "cross_acc_pct", "cross_f1", "cross_far_pct",
    "pre_cm", "train_epochs", "epoch_metrics",
]


class BoardClient:
    def __init__(self, port: str, role: str, baud: int = 115200) -> None:
        self.port = port
        self.role = role
        self.ser = serial.Serial(port, baud, timeout=0.15)
        time.sleep(1.5)
        self.ser.reset_input_buffer()

    def close(self) -> None:
        try:
            self.send("STOP")
        except Exception:
            pass
        self.ser.close()

    def send(self, cmd: str) -> None:
        self.ser.write((cmd.strip() + "\n").encode("utf-8"))
        self.ser.flush()

    def wait_prefix(self, prefixes: List[str], timeout: float = 10.0, echo: bool = False) -> Tuple[Optional[str], List[str]]:
        deadline = time.time() + timeout
        lines: List[str] = []
        while time.time() < deadline:
            raw = self.ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw:
                continue
            lines.append(raw)
            if echo:
                print(f"  [{self.role}] {raw}")
            if any(raw.startswith(p) for p in prefixes):
                return raw, lines
        return None, lines

    def ping(self) -> str:
        self.send("PING")
        resp, _ = self.wait_prefix(["OK PONG"], timeout=5.0)
        if not resp:
            raise RuntimeError(f"[{self.role}@{self.port}] No PING reply. Close Serial Monitor & check firmware.")
        return resp

    def init_random(self, seed: int) -> str:
        self.send(f"INIT {seed}")
        resp, _ = self.wait_prefix(["OK INIT", "ERR"], timeout=5.0)
        if not resp or resp.startswith("ERR"):
            raise RuntimeError(f"[{self.role}] INIT failed: {resp}")
        return resp

    def load_csv(self, csv_path: str, pool: str, clear_first: bool = True) -> int:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        feat_cols = [f"f{i}" for i in range(NUM_FEATS)]
        samples: List[Tuple[int, List[float]]] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                samples.append((int(row["class_id"]), [float(row[c]) for c in feat_cols]))

        if clear_first:
            self.send(f"CLEAR {pool}")
            self.wait_prefix(["OK CLEAR", "ERR"], timeout=3.0)

        loaded = 0
        for idx, (cls_id, feats) in enumerate(samples, start=1):
            ok = False
            for attempt in range(1, 4):
                self.ser.reset_input_buffer()
                self.send(f"LOAD_SAMPLE {cls_id} {pool}")
                ready, _ = self.wait_prefix(["READY_SAMPLE", "ERR"], timeout=3.0)
                if not ready or ready.startswith("ERR"):
                    if attempt == 3:
                        print(f"  [{self.role}] Load stopped at {loaded}/{len(samples)}: {ready}")
                    time.sleep(0.5)
                    continue

                # Send 36 floats in 6 small chunks (~55 B each) so Mbed OS 256 B USB-CDC RX never overflows
                for start in range(0, NUM_FEATS, 6):
                    part = ",".join(f"{v:.5f}" for v in feats[start:start + 6])
                    sep = "\n" if (start + 6 >= NUM_FEATS) else ","
                    self.ser.write((part + sep).encode("utf-8"))
                    self.ser.flush()
                    time.sleep(0.008)

                ack, _ = self.wait_prefix(["OK LOAD_SAMPLE", "ERR"], timeout=6.0)
                if ack and ack.startswith("OK LOAD_SAMPLE"):
                    ok = True
                    loaded += 1
                    break
                print(f"  [{self.role}] Sample {idx} ACK retry {attempt}/3 (got: {ack})")
                # Wait past firmware 5s timeout if a byte was ever lost before retrying
                time.sleep(1.0)
                self.ser.reset_input_buffer()

            if not ok:
                raise RuntimeError(f"[{self.role}] Failed to load sample {idx}/{len(samples)} into {pool}")
            if loaded % 25 == 0 or loaded == len(samples):
                print(f"  [{self.role}] Loaded {loaded}/{len(samples)} -> {pool}...")
        return loaded

    def train(self, epochs: int, lr: float) -> Dict[str, object]:
        self.send(f"TRAIN {epochs} {lr}")
        resp, lines = self.wait_prefix(["OK TRAIN", "ERR"], timeout=60.0)
        if not resp or resp.startswith("ERR"):
            raise RuntimeError(f"[{self.role}] TRAIN failed: {resp}")
        m = RE_TRAIN.match(resp)
        if not m:
            raise RuntimeError(f"[{self.role}] Could not parse TRAIN line: {resp}")
        epoch_metrics = []
        for line in lines:
            match = RE_EPOCH.match(line)
            if match:
                epoch_metrics.append({
                    "epoch": int(match.group(1)),
                    "total_epochs": int(match.group(2)),
                    "loss": float(match.group(3)),
                    "acc_pct": float(match.group(4)),
                })
        return {
            "ms": int(m.group(1)),
            "dw": float(m.group(2)),
            "n_train": int(m.group(3)),
            "loss": float(m.group(4)),
            "acc": float(m.group(5)),
            "train_epochs": epoch_metrics[0]["total_epochs"] if epoch_metrics else max(1, epochs),
            "epoch_metrics": epoch_metrics,
        }

    def evaluate(self) -> Optional[Dict[str, object]]:
        self.send("EVAL")
        resp, _ = self.wait_prefix(["OK EVAL", "ERR"], timeout=8.0)
        if not resp or resp.startswith("ERR"):
            return None
        # Drain the 6 human-readable CM lines quickly
        time.sleep(0.08)
        while self.ser.in_waiting > 0:
            self.ser.readline()
        m = RE_EVAL.match(resp)
        if not m:
            return None
        return {
            "acc": float(m.group(1)),
            "f1": float(m.group(2)),
            "far": float(m.group(3)),
            "infer_us": float(m.group(4)),
            "n_test": int(m.group(5)),
            "cm": m.group(6),
        }

    def ble_serve_once(self, timeout: float = 65.0) -> Tuple[bool, Dict[str, object]]:
        self.send("BLE_SERVE")
        resp, lines = self.wait_prefix(["OK BLE_SERVE", "ERR BLE_SERVE", "ERR BLE_INIT"], timeout=timeout, echo=True)
        if not resp or not resp.startswith("OK BLE_SERVE"):
            return False, {"error": resp or "timeout", "lines": lines}
        m = RE_BLE_SERVE.match(resp)
        if not m:
            return True, {}
        return True, {
            "updated": int(m.group(1)),
            "total_ms": int(m.group(2)),
            "bytes_tx": int(m.group(3)),
            "bytes_rx": int(m.group(4)),
            "bytes": int(m.group(3)) + int(m.group(4)),
            "global_sum": float(m.group(5)),
        }

    def ble_fedavg_once(self, max_attempts: int = 3) -> Tuple[bool, Dict[str, object]]:
        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                print(f"  [central] Retrying BLE_FEDAVG ({attempt}/{max_attempts})...")
                time.sleep(1.5)
            self.send("BLE_FEDAVG")
            resp, _ = self.wait_prefix(["OK BLE_FEDAVG", "ERR BLE_FEDAVG", "ERR BLE_INIT"], timeout=45.0, echo=True)
            if resp and resp.startswith("OK BLE_FEDAVG"):
                m = RE_BLE_FEDAVG.match(resp)
                if not m:
                    return True, {}
                return True, {
                    "n1": int(m.group(1)),
                    "n2": int(m.group(2)),
                    "up_ms": int(m.group(3)),
                    "down_ms": int(m.group(4)),
                    "total_ms": int(m.group(5)),
                    "retries": int(m.group(6)),
                    "bytes": int(m.group(7)),
                    "global_sum": float(m.group(8)),
                }
        return False, {"error": "ble_fedavg_failed_after_retries"}


def make_log_path(out_dir: str, tag: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(out_dir, f"stage3_ble_fedavg_{tag}_{ts}.csv")


def write_log(path: str, rows: List[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LOG_HEADER)
        w.writerows(rows)


def make_row(
    rnd: int,
    role: str,
    port: str,
    tr: Optional[Dict[str, object]] = None,
    pre: Optional[Dict[str, object]] = None,
    ble_ok: Optional[bool] = None,
    ble: Optional[Dict[str, object]] = None,
    post: Optional[Dict[str, object]] = None,
    cross: Optional[Dict[str, object]] = None,
) -> list:
    tr = tr or {}
    pre = pre or {}
    ble = ble or {}
    post = post or {}
    cross = cross or {}
    return [
        datetime.now().isoformat(timespec="seconds"),
        rnd,
        role,
        port,
        tr.get("n_train", ""),
        tr.get("ms", ""),
        tr.get("loss", ""),
        tr.get("acc", ""),
        tr.get("dw", ""),
        pre.get("acc", ""),
        pre.get("f1", ""),
        pre.get("far", ""),
        "" if ble_ok is None else (1 if ble_ok else 0),
        ble.get("up_ms", ""),
        ble.get("down_ms", ""),
        ble.get("total_ms", ""),
        ble.get("retries", ""),
        ble.get("bytes", ""),
        ble.get("global_sum", ""),
        post.get("acc", ""),
        post.get("f1", ""),
        post.get("far", ""),
        post.get("infer_us", ""),
        post.get("n_test", ""),
        post.get("cm", ""),
        cross.get("acc", ""),
        cross.get("f1", ""),
        cross.get("far", ""),
        pre.get("cm", ""),
        tr.get("train_epochs", ""),
        json.dumps(tr["epoch_metrics"]) if tr.get("epoch_metrics") else "",
    ]


def run_single_pc_role(args: argparse.Namespace) -> None:
    """Mode 1: Each PC runs this script for its own board (central OR peripheral)."""
    role = args.role
    node = BoardClient(args.port, role, args.baud)
    log_path = make_log_path(args.out_dir, role)
    rows: List[list] = []

    try:
        print(f"Connected: {node.ping()}")
        if not args.skip_load:
            if args.train_csv:
                n_tr = node.load_csv(args.train_csv, "TRAIN", clear_first=True)
                print(f"[{role}] Loaded {n_tr} TRAIN samples from {args.train_csv}")
            if args.test_csv:
                n_te = node.load_csv(args.test_csv, "TEST", clear_first=True)
                print(f"[{role}] Loaded {n_te} TEST samples from {args.test_csv}")

        print(f"[{role}] {node.init_random(args.seed)}")

        r0_eval = node.evaluate()
        if r0_eval:
            print(f"[Round 0 | Random Init] Acc={r0_eval['acc']:.2f}%  F1={r0_eval['f1']:.4f}  FAR={r0_eval['far']:.2f}%")
        rows.append(make_row(0, role, args.port, post=r0_eval))
        write_log(log_path, rows)

        for rnd in range(1, args.rounds + 1):
            print(f"\n==================== Round {rnd}/{args.rounds} ({role.upper()}) ====================")
            tr = node.train(args.local_epochs, args.lr)
            pre_eval = node.evaluate()
            pre_str = f"Acc={pre_eval['acc']:.2f}% F1={pre_eval['f1']:.4f}" if pre_eval else "N/A"
            print(f"  Local Train: {tr['ms']} ms | loss={tr['loss']:.4f} | dw={tr['dw']:.4f} | Pre-Sync {pre_str}")

            if role == "peripheral":
                print("  Starting BLE_SERVE (waiting for Board 1 BLE_FEDAVG)...")
                ble_ok, ble_info = node.ble_serve_once(timeout=90.0)
            else:
                if args.central_delay > 0:
                    print(f"  Waiting {args.central_delay:.1f}s for Board 2 to enter BLE_SERVE...")
                    time.sleep(args.central_delay)
                ble_ok, ble_info = node.ble_fedavg_once(max_attempts=3)

            if not ble_ok:
                print(f"  [WARNING] BLE sync failed on round {rnd}: {ble_info}")
                rows.append(make_row(rnd, role, args.port, tr=tr, pre=pre_eval, ble_ok=False, ble=ble_info))
                write_log(log_path, rows)
                if input("  Press Enter to retry next round, or 'q' to quit: ").strip().lower() == "q":
                    break
                continue

            post_eval = node.evaluate()
            if post_eval:
                print(
                    f"  Post-Sync Eval: Acc={post_eval['acc']:.2f}%  F1={post_eval['f1']:.4f}  "
                    f"FAR={post_eval['far']:.2f}%  infer={post_eval['infer_us']:.1f} us  "
                    f"sum={ble_info.get('global_sum', '')}"
                )

            rows.append(make_row(rnd, role, args.port, tr=tr, pre=pre_eval, ble_ok=True, ble=ble_info, post=post_eval))
            write_log(log_path, rows)

        # Optional cross-user evaluation on final global model
        if args.cross_test_csv:
            print(f"\n[{role}] Evaluating final BLE global model on cross-user TEST CSV: {args.cross_test_csv}")
            node.load_csv(args.cross_test_csv, "TEST", clear_first=True)
            cross_eval = node.evaluate()
            if cross_eval:
                print(f"  [Cross-User Final Global] Acc={cross_eval['acc']:.2f}%  F1={cross_eval['f1']:.4f}  FAR={cross_eval['far']:.2f}%")
                rows.append(make_row(args.rounds, f"{role}_cross", args.port, cross=cross_eval))
                write_log(log_path, rows)
            if args.test_csv:
                node.load_csv(args.test_csv, "TEST", clear_first=True)

        print(f"\nSaved BLE FedAvg log -> {log_path}")
        print("[Report Tip] Use experiments/plot_ble_fedavg.py on this CSV to generate Task 2/3 Report figures!")
    finally:
        node.close()


def run_dual_on_one_pc(args: argparse.Namespace) -> None:
    """Mode 2: One PC orchestrates both USB consoles while weights STILL travel wirelessly via BLE."""
    c_node = BoardClient(args.central_port, "central", args.baud)
    p_node = BoardClient(args.peripheral_port, "peripheral", args.baud)
    log_path = make_log_path(args.out_dir, "both")
    rows: List[list] = []

    try:
        print(f"Board 1 (Central)    : {c_node.ping()}")
        print(f"Board 2 (Peripheral) : {p_node.ping()}")

        if not args.skip_load:
            if args.central_train:
                print(f"Loaded {c_node.load_csv(args.central_train, 'TRAIN', True)} TRAIN -> Board 1")
            if args.central_test:
                print(f"Loaded {c_node.load_csv(args.central_test, 'TEST', True)} TEST  -> Board 1")
            if args.peripheral_train:
                print(f"Loaded {p_node.load_csv(args.peripheral_train, 'TRAIN', True)} TRAIN -> Board 2")
            if args.peripheral_test:
                print(f"Loaded {p_node.load_csv(args.peripheral_test, 'TEST', True)} TEST  -> Board 2")

        print(f"Init same random weights (seed={args.seed}) on both boards...")
        c_node.init_random(args.seed)
        p_node.init_random(args.seed)

        c0 = c_node.evaluate()
        p0 = p_node.evaluate()
        print(f"[Round 0 Random] Board 1 Acc={c0['acc'] if c0 else 'N/A'}% | Board 2 Acc={p0['acc'] if p0 else 'N/A'}%")
        rows.append(make_row(0, "central", args.central_port, post=c0))
        rows.append(make_row(0, "peripheral", args.peripheral_port, post=p0))
        write_log(log_path, rows)

        for rnd in range(1, args.rounds + 1):
            print(f"\n==================== BLE FedAvg Round {rnd}/{args.rounds} ====================")
            c_tr = c_node.train(args.local_epochs, args.lr)
            p_tr = p_node.train(args.local_epochs, args.lr)
            c_pre = c_node.evaluate()
            p_pre = p_node.evaluate()
            print(
                f"  Local Train -> B1: {c_tr['ms']}ms loss={c_tr['loss']:.4f} preAcc={c_pre['acc'] if c_pre else 'N/A'}% | "
                f"B2: {p_tr['ms']}ms loss={p_tr['loss']:.4f} preAcc={p_pre['acc'] if p_pre else 'N/A'}%"
            )

            # Start Peripheral BLE_SERVE in background thread, then Central BLE_FEDAVG
            p_result: Dict[str, object] = {"ok": False, "info": {}}

            def serve_worker():
                ok, info = p_node.ble_serve_once(timeout=65.0)
                p_result["ok"] = ok
                p_result["info"] = info

            t = threading.Thread(target=serve_worker, daemon=True)
            t.start()
            time.sleep(1.0)
            c_ok, c_ble = c_node.ble_fedavg_once(max_attempts=3)
            t.join(timeout=10.0)
            p_ok = bool(p_result["ok"])
            p_ble = p_result["info"] if isinstance(p_result["info"], dict) else {}

            c_post = c_node.evaluate()
            p_post = p_node.evaluate()

            print(
                f"  BLE Sync ({'OK' if (c_ok and p_ok) else 'FAIL'}) -> "
                f"up={c_ble.get('up_ms', '?')}ms down={c_ble.get('down_ms', '?')}ms total={c_ble.get('total_ms', '?')}ms "
                f"retries={c_ble.get('retries', '?')} sum={c_ble.get('global_sum', '?')}"
            )
            print(
                f"  Post-Sync Eval -> B1: Acc={c_post['acc'] if c_post else 'N/A'}% F1={c_post['f1'] if c_post else 'N/A'} | "
                f"B2: Acc={p_post['acc'] if p_post else 'N/A'}% F1={p_post['f1'] if p_post else 'N/A'}"
            )

            rows.append(make_row(rnd, "central", args.central_port, c_tr, c_pre, c_ok, c_ble, c_post))
            rows.append(make_row(rnd, "peripheral", args.peripheral_port, p_tr, p_pre, p_ok, p_ble, p_post))
            write_log(log_path, rows)

        # Automatic cross-user test if both test CSVs were provided
        if args.central_test and args.peripheral_test:
            print("\n==== Evaluating Final BLE Global Model on Cross-User Held-Out Sets ====")
            c_node.load_csv(args.peripheral_test, "TEST", clear_first=True)
            c_cross = c_node.evaluate()
            p_node.load_csv(args.central_test, "TEST", clear_first=True)
            p_cross = p_node.evaluate()
            print(f"  Board 1 global on User B test: Acc={c_cross['acc'] if c_cross else 'N/A'}% F1={c_cross['f1'] if c_cross else 'N/A'}")
            print(f"  Board 2 global on User A test: Acc={p_cross['acc'] if p_cross else 'N/A'}% F1={p_cross['f1'] if p_cross else 'N/A'}")
            rows.append(make_row(args.rounds, "central_on_userB", args.central_port, cross=c_cross))
            rows.append(make_row(args.rounds, "peripheral_on_userA", args.peripheral_port, cross=p_cross))
            write_log(log_path, rows)
            # Restore original test pools
            c_node.load_csv(args.central_test, "TEST", clear_first=True)
            p_node.load_csv(args.peripheral_test, "TEST", clear_first=True)

        print(f"\nAll rounds complete! Saved log -> {log_path}")
    finally:
        c_node.close()
        p_node.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated multi-round Board-to-Board BLE FedAvg runner.")
    parser.add_argument("--role", choices=["central", "peripheral", "both"], required=True,
                        help="'central' (PC 1), 'peripheral' (PC 2), or 'both' (1 PC with 2 USB ports)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--rounds", type=int, default=5, help="Number of BLE FedAvg rounds (default: 5)")
    parser.add_argument("--local-epochs", type=int, default=10, help="Local epochs per round (default: 10)")
    parser.add_argument("--lr", type=float, default=0.05, help="Local learning rate (default: 0.05)")
    parser.add_argument("--seed", type=int, default=42, help="Shared random init seed (default: 42)")
    parser.add_argument("--skip-load", action="store_true", help="Use datasets already stored in board SRAM")
    parser.add_argument("--out-dir", default=os.path.join("results", "logs"), help="Directory for output CSV logs")

    # Single-PC-per-board options
    parser.add_argument("--port", default=None, help="Serial port (for --role central or peripheral)")
    parser.add_argument("--train-csv", default=None, help="Local TRAIN CSV (for --role central or peripheral)")
    parser.add_argument("--test-csv", default=None, help="Local TEST CSV (for --role central or peripheral)")
    parser.add_argument("--cross-test-csv", default=None, help="Optional peer TEST CSV for final cross-user eval")
    parser.add_argument("--central-delay", type=float, default=2.0,
                        help="Seconds Central waits after local train so Peripheral enters BLE_SERVE first (default: 2.0)")

    # Dual-board-on-one-PC options
    parser.add_argument("--central-port", default=None, help="Board 1 COM port (for --role both)")
    parser.add_argument("--peripheral-port", default=None, help="Board 2 COM port (for --role both)")
    parser.add_argument("--central-train", default=None)
    parser.add_argument("--central-test", default=None)
    parser.add_argument("--peripheral-train", default=None)
    parser.add_argument("--peripheral-test", default=None)

    args = parser.parse_args()

    if args.role in ("central", "peripheral"):
        if not args.port:
            parser.error("--port is required for --role central or peripheral")
        run_single_pc_role(args)
    else:
        if not args.central_port or not args.peripheral_port:
            parser.error("--central-port and --peripheral-port are required for --role both")
        run_dual_on_one_pc(args)


if __name__ == "__main__":
    main()
