"""
Plot Board-to-Board BLE Federated Learning curves from stage3_ble_fedavg_*.csv logs.

Generates publication-ready figures in results/figures/:
  - fig2_ble_fedavg_convergence.png : Per-round Test Accuracy & Macro-F1 (Pre-Sync vs Post-Sync)
  - fig3_ble_comm_overhead.png      : Per-round BLE uplink/downlink latency breakdown

Usage:
    python experiments/plot_ble_fedavg.py --logs results/logs/stage3_ble_fedavg_both_*.csv
    python experiments/plot_ble_fedavg.py --logs results/logs/stage3_ble_fedavg_central_*.csv results/logs/stage3_ble_fedavg_peripheral_*.csv
"""

import argparse
import csv
import glob
import os
from collections import defaultdict

import matplotlib.pyplot as plt


def load_logs(patterns):
    files = []
    for p in patterns:
        matched = glob.glob(p)
        files.extend(matched if matched else [p])
    rows = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            rows.extend(list(csv.DictReader(f)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot BLE FedAvg convergence and latency figures.")
    parser.add_argument("--logs", nargs="+", required=True, help="One or more stage3_ble_fedavg_*.csv log files")
    parser.add_argument("--out-dir", default=os.path.join("results", "figures"), help="Output figure directory")
    args = parser.parse_args()

    rows = load_logs(args.logs)
    if not rows:
        print("No rows found in provided log files.")
        return

    os.makedirs(args.out_dir, exist_ok=True)

    by_role = defaultdict(list)
    for r in rows:
        role = r["role"]
        if role in ("central", "peripheral") and r.get("post_eval_acc_pct"):
            by_role[role].append({
                "round": int(r["round"]),
                "post_acc": float(r["post_eval_acc_pct"]),
                "post_f1": float(r["post_eval_f1"]) * 100.0 if r.get("post_eval_f1") else None,
                "pre_acc": float(r["pre_eval_acc_pct"]) if r.get("pre_eval_acc_pct") else None,
                "up_ms": float(r["ble_up_ms"]) if r.get("ble_up_ms") else None,
                "down_ms": float(r["ble_down_ms"]) if r.get("ble_down_ms") else None,
                "total_ms": float(r["ble_total_ms"]) if r.get("ble_total_ms") else None,
            })

    # Figure 1: Convergence curve
    plt.figure(figsize=(6.5, 4.0), dpi=300)
    styles = {"central": ("Board 1 (Central)", "o-"), "peripheral": ("Board 2 (Peripheral)", "s-")}
    for role, pts in by_role.items():
        pts.sort(key=lambda d: d["round"])
        xs = [d["round"] for d in pts]
        ys = [d["post_acc"] for d in pts]
        label, fmt = styles.get(role, (role, "o-"))
        plt.plot(xs, ys, fmt, linewidth=2, markersize=6, label=f"{label} (Post-BLE FedAvg)")

    plt.title("Board-to-Board BLE Federated Learning Convergence")
    plt.xlabel("Federated Round")
    plt.ylabel("Held-Out Test Accuracy (%)")
    plt.ylim(0, 105)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    fig1 = os.path.join(args.out_dir, "fig2_ble_fedavg_convergence.png")
    plt.savefig(fig1)
    plt.close()
    print(f"Saved: {fig1}")

    # Figure 2: BLE Latency breakdown (from central rows)
    c_pts = [d for d in by_role.get("central", []) if d["round"] >= 1 and d["up_ms"] is not None]
    if c_pts:
        c_pts.sort(key=lambda d: d["round"])
        xs = [d["round"] for d in c_pts]
        ups = [d["up_ms"] / 1000.0 for d in c_pts]
        downs = [d["down_ms"] / 1000.0 for d in c_pts]
        plt.figure(figsize=(6.0, 3.6), dpi=300)
        plt.bar(xs, ups, label="BLE Uplink (2.71 KB)")
        plt.bar(xs, downs, bottom=ups, label="BLE Downlink (2.71 KB)")
        plt.title("Per-Round Board-to-Board BLE Communication Time")
        plt.xlabel("Federated Round")
        plt.ylabel("Duration (seconds)")
        plt.xticks(xs)
        plt.grid(True, axis="y", linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        fig2 = os.path.join(args.out_dir, "fig3_ble_comm_overhead.png")
        plt.savefig(fig2)
        plt.close()
        print(f"Saved: {fig2}")


if __name__ == "__main__":
    main()
