"""
Plot Board-to-Board BLE Federated Learning curves from stage3_ble_fedavg_*.csv logs.

Generates publication-ready figures in results/figures/:
  - fig2_ble_fedavg_convergence.png : Per-round Test Accuracy & Macro-F1 (Pre-Sync vs Post-Sync)
  - fig3_ble_comm_overhead.png      : Per-round BLE uplink/downlink latency breakdown
  - fig4_training_curves_*.png      : Local training loss/accuracy and held-out test accuracy
  - fig5_confusion_matrix_*.png     : Final successful round, before/after synchronization
  - fig6_two_board_training_curves.png : Both boards' training and test curves in one figure

Usage:
    python experiments/plot_ble_fedavg.py --logs results/logs/stage3_ble_fedavg_both_*.csv
    python experiments/plot_ble_fedavg.py --logs results/logs/stage3_ble_fedavg_central_*.csv results/logs/stage3_ble_fedavg_peripheral_*.csv
"""

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

CLASS_NAMES = ["Swipe Left", "Swipe Right", "Circle", "Flip Shake", "Idle Disturb"]


def load_logs(patterns):
    files = []
    for p in patterns:
        matched = glob.glob(p)
        files.extend(matched if matched else [p])
    rows = []
    for path in dict.fromkeys(os.path.abspath(path) for path in files):
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["source_file"] = path
                rows.append(row)
    return rows


def training_series(rows, use_epochs=True):
    trained = [row for row in rows if row.get("train_loss") and int(row["round"]) > 0]
    epoch_positions, epoch_loss, epoch_accuracy = [], [], []
    offset = 0
    for row in trained:
        samples = json.loads(row.get("epoch_metrics") or "[]")
        for sample in samples:
            epoch_positions.append(offset + sample["epoch"])
            epoch_loss.append(sample["loss"])
            epoch_accuracy.append(sample["acc_pct"])
        if row.get("train_epochs"):
            offset += int(row["train_epochs"])
        elif samples:
            offset += samples[0]["total_epochs"]

    if use_epochs and epoch_positions:
        x_label = "Cumulative local epoch"
        x, loss, accuracy = epoch_positions, epoch_loss, epoch_accuracy
    else:
        # Older logs contain the final local epoch of each round only.
        x_label = "Federated round (final local epoch)"
        x = [int(row["round"]) for row in trained]
        loss = [float(row["train_loss"]) for row in trained]
        accuracy = [float(row["train_acc_pct"]) for row in trained]
    return x_label, x, loss, accuracy


def test_series(rows):
    # Keep failed synchronization rounds as gaps in the global-model curve.
    rounds = [int(row["round"]) for row in rows]
    pre = [float(row["pre_eval_acc_pct"]) if row.get("pre_eval_acc_pct") else float("nan") for row in rows]
    post = [float(row["post_eval_acc_pct"]) if row.get("post_eval_acc_pct") and
            (int(row["round"]) == 0 or row.get("ble_ok") == "1") else float("nan") for row in rows]
    return rounds, pre, post


def plot_training_curves(rows, role, tag, out_dir):
    x_label, x, loss, accuracy = training_series(rows)
    if not x:
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    fig.suptitle(f"FedGesture training curves — {role.capitalize()}", fontweight="bold")
    axes[0].plot(x, loss, "o-", markersize=3, color="#145d89")
    axes[0].set(xlabel=x_label, ylabel="Cross-entropy loss", title="Local training loss")
    axes[0].set_ylim(bottom=0)
    axes[1].plot(x, accuracy, "o-", markersize=3, color="#145d89")
    axes[1].set(xlabel=x_label, ylabel="Accuracy (%)", title="Local training accuracy", ylim=(0, 105))

    rounds, pre, post = test_series(rows)
    axes[2].plot(rounds, pre, "s--", color="#b95b18", label="Before FedAvg")
    axes[2].plot(rounds, post, "o-", color="#147d58", label="After FedAvg / initial")
    axes[2].set(xlabel="Federated round", ylabel="Accuracy (%)", title="Held-out test accuracy", ylim=(0, 105))
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)

    path = os.path.join(out_dir, f"fig4_training_curves_{tag}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_two_board_training_curves(central_rows, peripheral_rows, out_dir):
    boards = [
        ("Board 1 (Central)", "#145d89", central_rows),
        ("Board 2 (Peripheral)", "#b95b18", peripheral_rows),
    ]
    # Use the same horizontal scale for both boards, including older logs.
    use_epochs = all(training_series(rows)[0] == "Cumulative local epoch"
                     for _, _, rows in boards)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    fig.suptitle("FedGesture - two-board training curves", fontweight="bold")
    for label, color, rows in boards:
        x_label, x, loss, accuracy = training_series(rows, use_epochs)
        axes[0].plot(x, loss, "o-", color=color, markersize=3, label=label)
        axes[1].plot(x, accuracy, "o-", color=color, markersize=3, label=label)
        rounds, pre, post = test_series(rows)
        axes[2].plot(rounds, pre, "s--", color=color, markersize=4, label=f"{label} before")
        axes[2].plot(rounds, post, "o-", color=color, markersize=4, label=f"{label} after / initial")
    axes[0].set(xlabel=x_label, ylabel="Cross-entropy loss", title="Local training loss")
    axes[0].set_ylim(bottom=0)
    axes[1].set(xlabel=x_label, ylabel="Accuracy (%)", title="Local training accuracy", ylim=(0, 105))
    axes[2].set(xlabel="Federated round", ylabel="Accuracy (%)", title="Held-out test accuracy", ylim=(0, 105))
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    path = os.path.join(out_dir, "fig6_two_board_training_curves.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


def parse_confusion_matrix(value):
    counts = [int(cell) for cell in value.split(",")]
    size = len(CLASS_NAMES)
    if len(counts) != size * size or any(count < 0 for count in counts):
        raise ValueError(f"Expected a {size}x{size} confusion matrix of non-negative counts")
    return [counts[i:i + size] for i in range(0, len(counts), size)]


def plot_final_confusion_matrix(rows, role, tag, out_dir):
    successful = [row for row in rows if row.get("ble_ok") == "1" and row.get("post_cm")]
    if not successful:
        return
    final = successful[-1]
    matrices = []
    if final.get("pre_cm"):
        matrices.append(("Before FedAvg", parse_confusion_matrix(final["pre_cm"])))
    matrices.append(("After FedAvg", parse_confusion_matrix(final["post_cm"])))

    fig, axes = plt.subplots(1, len(matrices), figsize=(5.5 * len(matrices), 5),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{role.capitalize()} node — round {final['round']}", fontweight="bold")
    max_count = max(max(row) for _, matrix in matrices for row in matrix)
    for ax, (title, matrix) in zip(axes[0], matrices):
        total = sum(sum(row) for row in matrix)
        expected = final.get("n_test")
        if expected and total != int(expected):
            raise ValueError(f"Confusion matrix contains {total} samples, expected {expected}")
        correct = sum(matrix[i][i] for i in range(len(CLASS_NAMES)))
        acc = 100.0 * correct / total if total else 0.0
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, max_count))
        ax.set(title=f"{title}\nAccuracy {acc:.1f}% (n={total})",
               xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
               xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
               xlabel="Predicted class", ylabel="True class")
        ax.tick_params(axis="x", labelrotation=35)
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                ax.text(j, i, str(count), ha="center", va="center",
                        color="white" if count > max_count / 2 else "#172b4d")
    fig.colorbar(im, ax=axes[0].tolist(), label="Test samples", shrink=0.8)
    path = os.path.join(out_dir, f"fig5_confusion_matrix_{tag}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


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

    # A role can have several independent experiments. Keep each run's new plots separate.
    runs = defaultdict(list)
    for row in rows:
        if row["role"] in ("central", "peripheral"):
            runs[(row["source_file"], row["role"])].append(row)
    for (source, role), run_rows in runs.items():
        run_rows.sort(key=lambda row: int(row["round"]))
        tag = f"{Path(source).stem}_{role}"
        plot_training_curves(run_rows, role, tag, args.out_dir)
        plot_final_confusion_matrix(run_rows, role, tag, args.out_dir)

    central_runs = [run_rows for (_, role), run_rows in runs.items() if role == "central"]
    peripheral_runs = [run_rows for (_, role), run_rows in runs.items() if role == "peripheral"]
    if len(central_runs) == len(peripheral_runs) == 1:
        plot_two_board_training_curves(central_runs[0], peripheral_runs[0], args.out_dir)
    elif central_runs and peripheral_runs:
        print("For the two-board comparison, pass only the logs from one experiment.")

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
