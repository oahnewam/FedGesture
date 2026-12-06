"""
FedGesture One-Stop Dataset Recorder (20 TRAIN + 10 TEST per class)

Records 5 gesture classes directly from an Arduino Nano 33 BLE Sense running
firmware/fedgesture_node/fedgesture_node.ino:
  - TRAIN set: 20 samples/class x 5 classes = 100 samples -> <user>_<board>_train.csv
  - TEST  set: 10 samples/class x 5 classes =  50 samples -> <user>_<board>_test.csv
Output CSV files are saved under the repository's data/raw/ directory and are
compatible with coordinator/load_dataset.py and experiments/eval_baselines.py.
Replacing a class saves a new CSV in that directory.
Each capture starts after a reset interval (3 seconds by default).

Usage (interactive - easiest):
    python record_dataset.py

Usage (CLI arguments):
    python record_dataset.py --port COM5 --user userA --board board1
    python record_dataset.py --port COM5 --user userB --board board2 --train-per-class 20 --test-per-class 10
    python record_dataset.py --port COM5 --user userA --board board1 --only test
    python record_dataset.py --replace-class 4 --pool TRAIN --count 20 --csv userA_board1_train.csv
"""

import argparse
import csv
import math
import os
import re
import sys
import time
from datetime import datetime
from typing import List, Optional, Tuple

try:
    import msvcrt
except ImportError:
    msvcrt = None

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    print("ERROR: pyserial is not installed.")
    print("Install it first via:  pip install pyserial")
    sys.exit(1)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "raw")
DEFAULT_RESET_SECONDS = 3.0

CLASSES = [
    (0, "Swipe_Left",   "水平干脆向左挥出 20-30 cm，停稳等灯灭后慢速回中位"),
    (1, "Swipe_Right",  "水平干脆向右挥出 20-30 cm，停稳等灯灭后慢速回中位"),
    (2, "Circle",       "空中顺时针利落画完整一圈（约 1.0-1.4 s）并停稳"),
    (3, "Flip_Shake",   "原地绕小臂轴快速翻腕 180° 再翻回正面（力度适中）"),
    (4, "Idle_Disturb", "轻度日常干扰：轻拿、轻放、小幅调姿（切忌大幅甩动！）"),
]

SAMPLE_RE = re.compile(
    r"^SAMPLE\s+pool=(\w+)\s+class=(\d+)\s+count=(\d+)\s+dur=(\d+)\s+frames=(\d+)\s+feat=(.+)$"
)

CSV_HEADER = [
    "timestamp", "user", "board", "session", "pool",
    "class_id", "class_name", "dur_ms", "frames"
] + [f"f{i}" for i in range(36)]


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
        desc_l = (p.description or "").lower()
        if "arduino" in desc_l or "nano" in desc_l or "usb serial" in desc_l:
            default_idx = idx
            mark = "  <-- 推荐"
        print(f"  [{idx}] {p.device} — {p.description}{mark}")

    choice = input(f"请选择序号或直接输入端口名 [默认 {ports[default_idx].device}]: ").strip()
    if not choice:
        return ports[default_idx].device
    if choice.isdigit() and 0 <= int(choice) < len(ports):
        return ports[int(choice)].device
    return choice


def make_safe_csv_path(base_name: str) -> str:
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    path = os.path.join(RAW_DATA_DIR, base_name)
    if os.path.exists(path):
        stem, ext = os.path.splitext(base_name)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = os.path.join(RAW_DATA_DIR, f"{stem}_{ts}{ext}")
    return path


def save_rows(csv_path: str, rows: List[list]) -> None:
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)


def flush_keyboard() -> None:
    if msvcrt is not None:
        while msvcrt.kbhit():
            msvcrt.getch()


def undo_pressed() -> bool:
    return msvcrt is not None and msvcrt.kbhit() and msvcrt.getch() in (b"u", b"U")


def capture_one_sample(
    ser: serial.Serial,
    cls_id: int,
    pool: str,
    allow_live_undo: bool = False,
    *,
    reset_seconds: float = DEFAULT_RESET_SECONDS,
) -> Tuple[str, Optional[Tuple[int, int, int, List[float]]]]:
    """
    Returns ("OK", (pool_total, dur_ms, frames, feats)),
            ("UNDO", None) if user pressed 'u' before performing next gesture,
            or ("ERR", None) on board error.
    """
    flush_keyboard()
    print(f"  请回到起始姿势并停稳（{reset_seconds:g} 秒）...", flush=True)
    if allow_live_undo and msvcrt is not None:
        deadline = time.monotonic() + reset_seconds
        while (remaining := deadline - time.monotonic()) > 0:
            if undo_pressed():
                return "UNDO", None
            time.sleep(min(remaining, 0.05))
    else:
        time.sleep(reset_seconds)

    send_cmd(ser, f"COLLECT {cls_id} {pool}")
    ready, _ = wait_for_prefix(ser, ["READY_CAPTURE", "ERR"], timeout=3.0)
    if not ready or ready.startswith("ERR"):
        print(f"\n  [Board Error] {ready}")
        return "ERR", None

    print("  现在做动作...", end="", flush=True)
    sample_line = None
    while True:
        if allow_live_undo and undo_pressed():
            send_cmd(ser, "STOP")
            wait_for_prefix(ser, ["OK STOP"], timeout=2.0)
            return "UNDO", None

        raw = ser.readline().decode("utf-8", errors="ignore").strip()
        if not raw:
            continue
        if raw.startswith("SAMPLE "):
            sample_line = raw
        elif raw.startswith("OK SAMPLE"):
            break
        elif raw.startswith("ERR "):
            print(f"\n  [Board Error] {raw}")
            return "ERR", None

    if not sample_line:
        return "ERR", None

    m = SAMPLE_RE.match(sample_line)
    if not m:
        print(f"\n  [Parse Warning] {sample_line}")
        return "ERR", None

    _, _, cnt_str, dur_str, frames_str, feat_str = m.groups()
    feats = [float(x) for x in feat_str.split(",")]
    if len(feats) != 36:
        print(f"\n  [Parse Warning] expected 36 features, got {len(feats)}")
        return "ERR", None

    return "OK", (int(cnt_str), int(dur_str), int(frames_str), feats)


def record_split(
    ser: serial.Serial,
    user: str,
    board: str,
    pool: str,
    session_label: str,
    per_class: int,
    csv_path: str,
    *,
    reset_seconds: float = DEFAULT_RESET_SECONDS,
) -> List[list]:
    print("\n" + "#" * 64)
    print(f"  开始录制 [{pool}] 集：每类 {per_class} 条（共 {per_class * len(CLASSES)} 条）")
    print(f"  输出文件：{csv_path}")
    print("#" * 64)

    send_cmd(ser, f"CLEAR {pool}")
    clr_resp, _ = wait_for_prefix(ser, ["OK CLEAR", "ERR"], timeout=3.0)
    print(f"板端清空 [{pool}] 池: {clr_resp}")

    all_rows: List[list] = []

    for cls_id, cls_name, tip in CLASSES:
        while True:
            print("\n" + "-" * 64)
            print(f"类别 {cls_id}: {cls_name}  |  目标 {per_class} 条 -> [{pool}]")
            print(f"动作规范: {tip}")
            if pool == "TRAIN" and per_class >= 16:
                half = per_class // 2
                print(f"多握姿建议: 前 {half} 条用常规平握，后 {per_class - half} 条可略微倾斜自然握姿。")
            cmd = input("准备好后按 [Enter] 开始本类录制（输入 skip 跳过本类）: ").strip().lower()
            if cmd == "skip":
                break

            cls_rows: List[list] = []
            durs: List[int] = []
            aborted = False

            if msvcrt is not None:
                print("  [提示] 录制中途如刚那条录错，在挥下一条前直接按键盘 'u' 键（免回车）即可立刻撤回！")

            k = 1
            while k <= per_class:
                if pool == "TRAIN" and per_class >= 16 and k == (per_class // 2) + 1:
                    print(f"  >>> 已完成前半段 ({k - 1}/{per_class})，可稍微调整握持倾角后继续 <<<")

                print(f"  [{cls_name}] {k:02d}/{per_class}")
                status, res = capture_one_sample(
                    ser, cls_id, pool, allow_live_undo=bool(cls_rows), reset_seconds=reset_seconds
                )
                if status == "UNDO":
                    send_cmd(ser, f"UNDO {pool}")
                    undo_resp, _ = wait_for_prefix(ser, ["OK UNDO", "ERR"], timeout=3.0)
                    cls_rows.pop()
                    durs.pop()
                    k -= 1
                    print(f"\n  <<< 已撤回第 {k:02d} 条 ({undo_resp})，请重录该条！>>>")
                    continue
                if status != "OK" or res is None:
                    aborted = True
                    break
                pool_total, dur_ms, frames, feats = res
                durs.append(dur_ms)
                print(f" OK (dur={dur_ms}ms, frames={frames}, board_{pool.lower()}={pool_total})")

                cls_rows.append([
                    datetime.now().isoformat(timespec="seconds"),
                    user, board, session_label, pool,
                    cls_id, cls_name, dur_ms, frames
                ] + feats)
                k += 1

            if aborted:
                print("  本类录制中断，正在清理本类已录样本...")
                send_cmd(ser, f"CLEAR_CLASS {cls_id} {pool}")
                wait_for_prefix(ser, ["OK CLEAR_CLASS", "ERR"], timeout=3.0)
                continue

            avg_dur = sum(durs) / len(durs) if durs else 0.0
            print(f"  完成 {cls_name} ({len(cls_rows)} 条，平均耗时 {avg_dur:.0f} ms)。")

            while True:
                action = input("  按 [Enter] 保存并继续下一类 | 输入 'u' 撤销重录最后1条 | 输入 'r' 整类重录: ").strip().lower()
                if action == "":
                    all_rows.extend(cls_rows)
                    save_rows(csv_path, all_rows)
                    print(f"  已实时写入磁盘 ({len(all_rows)} 条) -> {os.path.basename(csv_path)}")
                    break
                elif action == "u" and cls_rows:
                    send_cmd(ser, f"UNDO {pool}")
                    undo_resp, _ = wait_for_prefix(ser, ["OK UNDO", "ERR"], timeout=3.0)
                    cls_rows.pop()
                    durs.pop()
                    print(f"  已撤销最后 1 条 ({undo_resp})，准备重录 [{cls_name}]。")
                    st2, res = capture_one_sample(ser, cls_id, pool, reset_seconds=reset_seconds)
                    if st2 == "OK" and res is not None:
                        pool_total, dur_ms, frames, feats = res
                        durs.append(dur_ms)
                        cls_rows.append([
                            datetime.now().isoformat(timespec="seconds"),
                            user, board, session_label, pool,
                            cls_id, cls_name, dur_ms, frames
                        ] + feats)
                        print(f" 重录 OK (dur={dur_ms}ms, frames={frames})")
                elif action == "r":
                    send_cmd(ser, f"CLEAR_CLASS {cls_id} {pool}")
                    clr_c, _ = wait_for_prefix(ser, ["OK CLEAR_CLASS", "ERR"], timeout=3.0)
                    print(f"  已清空板端 {cls_name} ({clr_c})，准备重新录制本类...")
                    break
                else:
                    print("  无效输入，请按 Enter / 输入 u / 输入 r。")

            if action == "":
                break

    return all_rows


def quick_board_verify(ser: serial.Serial) -> None:
    print("\n" + "=" * 64)
    print("  正在用刚录好的数据在 Arduino 板上从零训练并验证质量...")
    print("=" * 64)

    send_cmd(ser, "INIT 42")
    init_r, _ = wait_for_prefix(ser, ["OK INIT"], timeout=3.0)
    print(f"  {init_r}")

    send_cmd(ser, "EVAL")
    pre_eval, _ = wait_for_prefix(ser, ["OK EVAL", "ERR"], timeout=5.0)
    print(f"  [训练前随机权重] {pre_eval}")

    send_cmd(ser, "TRAIN 60 0.05")
    deadline = time.time() + 30.0
    while time.time() < deadline:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        if line.startswith("EPOCH ") or line.startswith("OK TRAIN") or line.startswith("ERR "):
            print(f"  {line}")
            if line.startswith("OK TRAIN") or line.startswith("ERR "):
                break

    send_cmd(ser, "EVAL")
    deadline = time.time() + 5.0
    while time.time() < deadline:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        print(f"  {line}")
        if line.strip().startswith("4:"):
            break


def replace_single_class_in_csv(
    ser: serial.Serial,
    csv_path: str,
    target_class: int,
    pool: str,
    count: int,
    *,
    reset_seconds: float = DEFAULT_RESET_SECONDS,
) -> None:
    if not os.path.isabs(csv_path) and not os.path.exists(csv_path):
        for directory in (RAW_DATA_DIR, SCRIPT_DIR):
            candidate = os.path.join(directory, csv_path)
            if os.path.isfile(candidate):
                csv_path = candidate
                break
    if not os.path.exists(csv_path):
        print(f"ERROR: 找不到 CSV 文件: {csv_path}")
        sys.exit(1)

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        existing_rows = list(reader)

    if not header or len(header) < 9:
        print(f"ERROR: CSV 表头格式无效: {csv_path}")
        sys.exit(1)

    kept_rows = [r for r in existing_rows if len(r) >= 9 and int(r[5]) != target_class]
    removed_n = len(existing_rows) - len(kept_rows)

    # Infer user / board / session metadata from existing rows
    ref = kept_rows[0] if kept_rows else (existing_rows[0] if existing_rows else None)
    user = ref[1] if ref else "userA"
    board = ref[2] if ref else "board1"
    session_label = ref[3] if ref else ("train_s1" if pool == "TRAIN" else "test_s2")

    cls_id, cls_name, tip = CLASSES[target_class]
    print("\n" + "#" * 64)
    print(f"  单类替换模式: 仅重录 Class {cls_id} ({cls_name}) 共 {count} 条 -> [{pool}]")
    print(f"  源文件: {csv_path}")
    print(f"  已保留其他类别 {len(kept_rows)} 条，将替换原有的 {removed_n} 条 {cls_name}")
    print("#" * 64)

    while True:
        send_cmd(ser, f"CLEAR_CLASS {cls_id} {pool}")
        clr_c, _ = wait_for_prefix(ser, ["OK CLEAR_CLASS", "ERR"], timeout=3.0)
        print(f"板端清空 Class {cls_id} ({pool}): {clr_c}")

        print(f"\n动作规范: {tip}")
        if msvcrt is not None:
            print("[提示] 中途录错可在挥下一条前按键盘 'u' 键（免回车）立刻撤回上一条！")
        input("准备好后按 [Enter] 开始录制...")

        new_rows: List[list] = []
        durs: List[int] = []
        k = 1
        aborted = False
        while k <= count:
            print(f"  [{cls_name}] {k:02d}/{count}")
            status, res = capture_one_sample(
                ser, cls_id, pool, allow_live_undo=bool(new_rows), reset_seconds=reset_seconds
            )
            if status == "UNDO":
                send_cmd(ser, f"UNDO {pool}")
                undo_resp, _ = wait_for_prefix(ser, ["OK UNDO", "ERR"], timeout=3.0)
                new_rows.pop()
                durs.pop()
                k -= 1
                print(f"\n  <<< 已撤回第 {k:02d} 条 ({undo_resp})，请重录该条！>>>")
                continue
            if status != "OK" or res is None:
                aborted = True
                break
            pool_total, dur_ms, frames, feats = res
            durs.append(dur_ms)
            print(f" OK (dur={dur_ms}ms, frames={frames}, board_{pool.lower()}={pool_total})")
            new_rows.append([
                datetime.now().isoformat(timespec="seconds"),
                user, board, session_label, pool,
                cls_id, cls_name, dur_ms, frames
            ] + feats)
            k += 1

        if aborted:
            continue

        avg_dur = sum(durs) / len(durs) if durs else 0.0
        print(f"  完成 {cls_name} ({len(new_rows)} 条，平均耗时 {avg_dur:.0f} ms)。")

        while True:
            action = input("  按 [Enter] 合并并另存 CSV | 输入 'u' 撤销重录最后1条 | 输入 'r' 整类重录: ").strip().lower()
            if action == "":
                merged = kept_rows + new_rows
                merged.sort(key=lambda r: int(r[5]))
                output_path = make_safe_csv_path(os.path.basename(csv_path))
                save_rows(output_path, merged)
                print(f"\n已保存 {output_path}（总计 {len(merged)} 条，其中 {cls_name}={len(new_rows)} 条）！")
                return
            elif action == "u" and new_rows:
                send_cmd(ser, f"UNDO {pool}")
                undo_resp, _ = wait_for_prefix(ser, ["OK UNDO", "ERR"], timeout=3.0)
                new_rows.pop()
                durs.pop()
                print(f"  已撤销最后 1 条 ({undo_resp})，准备重录 [{cls_name}]。")
                st2, res = capture_one_sample(ser, cls_id, pool, reset_seconds=reset_seconds)
                if st2 == "OK" and res is not None:
                    pool_total, dur_ms, frames, feats = res
                    durs.append(dur_ms)
                    new_rows.append([
                        datetime.now().isoformat(timespec="seconds"),
                        user, board, session_label, pool,
                        cls_id, cls_name, dur_ms, frames
                    ] + feats)
                    print(f" 重录 OK (dur={dur_ms}ms, frames={frames})")
            elif action == "r":
                print("  准备重新录制本类...")
                break
            else:
                print("  无效输入，请按 Enter / 输入 u / 输入 r。")


def choose_csv_interactive() -> str:
    csvs = [
        os.path.join(directory, name)
        for directory in (RAW_DATA_DIR, SCRIPT_DIR)
        if os.path.isdir(directory)
        for name in sorted(os.listdir(directory))
        if name.lower().endswith(".csv") and os.path.isfile(os.path.join(directory, name))
    ]
    if not csvs:
        return input("未找到 CSV，请手动输入 CSV 路径: ").strip().strip('"')
    print("\n可选的 CSV 文件：")
    for idx, path in enumerate(csvs):
        print(f"  [{idx}] {path}")
    choice = input("请选择源 CSV 序号（或直接输入路径）[默认 0]: ").strip().strip('"')
    if not choice:
        return csvs[0]
    if choice.isdigit() and 0 <= int(choice) < len(csvs):
        return csvs[int(choice)]
    return choice


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 20 TRAIN + 10 TEST gestures per class.")
    parser.add_argument("--port", default=None, help="Serial port (e.g., COM5). Prompts if omitted.")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    parser.add_argument("--user", default=None, help="User ID (e.g., userA, userB, userC_unseen)")
    parser.add_argument("--board", default=None, help="Board ID (e.g., board1, board2)")
    parser.add_argument("--train-per-class", type=int, default=20, help="TRAIN samples per class (default: 20)")
    parser.add_argument("--test-per-class", type=int, default=10, help="TEST samples per class (default: 10)")
    parser.add_argument("--reset-seconds", type=float, default=DEFAULT_RESET_SECONDS,
                        help="Seconds to return to the starting position before each capture (default: %(default)g)")
    parser.add_argument("--only", choices=["both", "train", "test"], default="both", help="Which split(s) to record")
    parser.add_argument("--replace-class", type=int, choices=[0, 1, 2, 3, 4], default=None,
                        help="Replace ONLY this class (0..4) inside an existing CSV file")
    parser.add_argument("--pool", choices=["TRAIN", "TEST"], default="TRAIN",
                        help="Target board pool when using --replace-class (default: TRAIN)")
    parser.add_argument("--count", type=int, default=None,
                        help="Number of samples to record when using --replace-class (default: 20 for TRAIN, 10 for TEST)")
    parser.add_argument("--csv", default=None,
                        help="Source CSV for --replace-class (the result is saved as a new CSV)")
    args = parser.parse_args()
    if not math.isfinite(args.reset_seconds) or args.reset_seconds <= 0:
        parser.error("--reset-seconds must be a positive, finite number")

    print("================================================================")
    print("  FedGesture 数据集录制工具（默认每类 20 TRAIN + 10 TEST）")
    print("  注意：运行前请确保已关闭 Arduino IDE 的 Serial Monitor！")
    print("================================================================")

    # Interactive mode menu when launched directly (e.g. VS Code Run button without CLI flags)
    if args.replace_class is None and args.user is None and args.only == "both":
        print("\n请选择操作模式：")
        print("  [1] 录制完整数据集（每类 20 TRAIN + 10 TEST）")
        print("  [2] 单独重录已有 CSV 中的某一个动作并另存（例如 4:Idle_Disturb）")
        mode_sel = input("请输入选项 [1/2，默认 1]: ").strip()
        if mode_sel == "2":
            args.csv = choose_csv_interactive()
            print("\n动作编号：0=Swipe_Left  1=Swipe_Right  2=Circle  3=Flip_Shake  4=Idle_Disturb")
            cls_in = input("请输入要单独重录的类别编号 (0-4) [默认 4]: ").strip()
            args.replace_class = int(cls_in) if cls_in in ("0", "1", "2", "3", "4") else 4
            default_pool = "TEST" if "test" in os.path.basename(args.csv).lower() else "TRAIN"
            pool_in = input(f"目标池子 (TRAIN / TEST) [默认 {default_pool}]: ").strip().upper()
            args.pool = pool_in if pool_in in ("TRAIN", "TEST") else default_pool
            default_cnt = 10 if args.pool == "TEST" else 20
            cnt_in = input(f"重录条数 [默认 {default_cnt}]: ").strip()
            args.count = int(cnt_in) if cnt_in.isdigit() and int(cnt_in) > 0 else default_cnt

    port = args.port or choose_port_interactive()

    if args.replace_class is not None:
        if not args.csv:
            print("ERROR: 使用 --replace-class 时必须通过 --csv 指定源 CSV 文件路径。")
            sys.exit(1)
        cnt = args.count if args.count is not None else (20 if args.pool == "TRAIN" else 10)
        print(f"\n正在连接 {port} @ {args.baud} baud...")
        ser = serial.Serial(port, args.baud, timeout=0.08)
        time.sleep(1.5)
        ser.reset_input_buffer()
        try:
            send_cmd(ser, "PING")
            pong, _ = wait_for_prefix(ser, ["OK PONG"], timeout=5.0)
            if not pong:
                print("ERROR: 板子未响应 PING。请确认已烧录 fedgesture_node.ino 且已关闭 Serial Monitor。")
                sys.exit(1)
            print(f"连接成功: {pong}")
            replace_single_class_in_csv(ser, args.csv, args.replace_class, args.pool, cnt,
                                        reset_seconds=args.reset_seconds)
        except KeyboardInterrupt:
            print("\n[已中断] 原 CSV 未被修改。")
        finally:
            send_cmd(ser, "STOP")
            ser.close()
        return

    user = args.user or (input("请输入录制用户代号（如 userA / userB）[默认 userA]: ").strip() or "userA")
    board = args.board or (input("请输入板子编号（如 board1 / board2）[默认 board1]: ").strip() or "board1")

    print(f"\n正在连接 {port} @ {args.baud} baud...")
    ser = serial.Serial(port, args.baud, timeout=0.08)
    time.sleep(1.5)
    ser.reset_input_buffer()

    try:
        send_cmd(ser, "PING")
        pong, _ = wait_for_prefix(ser, ["OK PONG"], timeout=5.0)
        if not pong:
            print("ERROR: 板子未响应 PING。请确认已烧录最新版 fedgesture_node.ino 且已关闭 Serial Monitor。")
            sys.exit(1)
        print(f"连接成功: {pong}")

        cal_ans = input("是否现在平放板子 2 秒校准陀螺仪零偏？[Y/n]: ").strip().lower()
        if cal_ans != "n":
            print("请保持板子平放静止 ~2 秒...")
            send_cmd(ser, "CAL")
            cal_r, _ = wait_for_prefix(ser, ["OK CAL"], timeout=8.0)
            print(f"校准完成: {cal_r}")

        train_rows: List[list] = []
        test_rows: List[list] = []
        train_csv = make_safe_csv_path(f"{user}_{board}_train.csv")
        test_csv = make_safe_csv_path(f"{user}_{board}_test.csv")

        if args.only in ("both", "train"):
            train_rows = record_split(
                ser, user, board, "TRAIN", "train_s1", args.train_per_class, train_csv,
                reset_seconds=args.reset_seconds,
            )

        if args.only in ("both", "test"):
            if args.only == "both":
                print("\n" + "!" * 64)
                print("  【防数据泄漏关键步骤】")
                print("  请先将板子放下休息 5 秒，再自然重新拿起，然后开始录制独立 TEST 集！")
                print("!" * 64)
                input("放下并重新握好板子后，按 [Enter] 继续录制 TEST 集...")
            test_rows = record_split(
                ser, user, board, "TEST", "test_s2", args.test_per_class, test_csv,
                reset_seconds=args.reset_seconds,
            )

        print("\n" + "=" * 64)
        print("  录制完成汇总")
        if train_rows:
            print(f"  TRAIN ({len(train_rows)} 条) -> {train_csv}")
        if test_rows:
            print(f"  TEST  ({len(test_rows)} 条) -> {test_csv}")
        print("=" * 64)

        if train_rows and test_rows:
            verify_ans = input("\n是否立刻在板上从零训练 (TRAIN 60 0.05) 检验刚录好的数据集质量？[Y/n]: ").strip().lower()
            if verify_ans != "n":
                quick_board_verify(ser)

    except KeyboardInterrupt:
        print("\n[已中断] 已完成类别的数据均已实时保存到 CSV。")
    finally:
        send_cmd(ser, "STOP")
        ser.close()


if __name__ == "__main__":
    main()
