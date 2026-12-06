"""
FedGesture Offline Baseline & Federated Learning Evaluation Suite (Zero external deps)

Evaluates on the repository's real collected session CSVs in data/raw/:
  - User A (Board 1): userA_board1_train.csv (n=100) / userA_board1_test.csv (n=50)
  - User B (Board 2): userB_board2_train.csv (n=100) / userB_board2_test.csv (n=50)

Compares (matching Proposal & Report Task 3):
  1. 1-NN Template Matching baseline (Euclidean distance on 36-D features)
  2. Local-Only MLP (Board 1 / User A only, 60 epochs)
  3. Local-Only MLP (Board 2 / User B only, 60 epochs)
  4. FedAvg (R=5,  E=10, lr=0.05) — mirrors initial 5-round BLE run (shows Client Drift)
  5. FedAvg (R=10, E=5,  lr=0.05) — reduced Client Drift with same 50-epoch local budget
  6. FedAvg (R=10, E=5) + 5-epoch Local Personalization (lr=0.02)
  7. Centralized Upper Bound MLP (pooled train A+B, 60 epochs)

Writes reproducible Report table -> results/tables/baseline_comparison.csv

Usage:
    python experiments/eval_baselines.py
"""

import csv
import math
import os
import random
from typing import Dict, List, Tuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw")
OUT_CSV = os.path.join(REPO_ROOT, "results", "tables", "baseline_comparison.csv")

NUM_FEATS = 36
HIDDEN_DIM = 16
NUM_CLASSES = 5


def load_csv(path: str) -> Tuple[List[List[float]], List[int]]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X = [[float(r[f"f{i}"]) for i in range(NUM_FEATS)] for r in rows]
    y = [int(r["class_id"]) for r in rows]
    return X, y


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, object]:
    cm = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    correct = 0
    dist_tot = 0
    dist_fa = 0
    for gt, pr in zip(y_true, y_pred):
        cm[gt][pr] += 1
        if gt == pr:
            correct += 1
        if gt == 4:
            dist_tot += 1
            if pr != 4:
                dist_fa += 1

    f1_sum = 0.0
    active = 0
    for c in range(NUM_CLASSES):
        tp = cm[c][c]
        row_s = sum(cm[c])
        col_s = sum(cm[r][c] for r in range(NUM_CLASSES))
        if row_s > 0:
            active += 1
            denom = row_s + col_s
            f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0

    acc = 100.0 * correct / len(y_true)
    macro_f1 = (f1_sum / active) if active > 0 else 0.0
    far = (100.0 * dist_fa / dist_tot) if dist_tot > 0 else 0.0
    return {"acc": acc, "f1": macro_f1, "far": far, "cm": cm}


def predict_1nn(X_train: List[List[float]], y_train: List[int], X_test: List[List[float]]) -> List[int]:
    preds = []
    for x in X_test:
        best_d = 1e30
        best_y = 0
        for xt, yt in zip(X_train, y_train):
            d = sum((a - b) ** 2 for a, b in zip(x, xt))
            if d < best_d:
                best_d = d
                best_y = yt
        preds.append(best_y)
    return preds


def init_mlp(seed: int = 42):
    r = random.Random(seed)
    l1 = math.sqrt(6.0 / NUM_FEATS)
    l2 = math.sqrt(6.0 / HIDDEN_DIM)
    return (
        [[r.uniform(-l1, l1) for _ in range(NUM_FEATS)] for _ in range(HIDDEN_DIM)],
        [0.0] * HIDDEN_DIM,
        [[r.uniform(-l2, l2) for _ in range(HIDDEN_DIM)] for _ in range(NUM_CLASSES)],
        [0.0] * NUM_CLASSES,
    )


def clone_mlp(m):
    return ([row[:] for row in m[0]], m[1][:], [row[:] for row in m[2]], m[3][:])


def forward_mlp(m, x: List[float]):
    W1, b1, W2, b2 = m
    h = [max(0.0, b1[j] + sum(W1[j][i] * x[i] for i in range(NUM_FEATS))) for j in range(HIDDEN_DIM)]
    z = [b2[c] + sum(W2[c][j] * h[j] for j in range(HIDDEN_DIM)) for c in range(NUM_CLASSES)]
    mz = max(z)
    ex = [math.exp(v - mz) for v in z]
    s = sum(ex)
    return h, [v / s for v in ex]


def predict_mlp(m, X: List[List[float]]) -> List[int]:
    preds = []
    for x in X:
        _, p = forward_mlp(m, x)
        preds.append(max(range(NUM_CLASSES), key=lambda k: p[k]))
    return preds


def train_mlp(m, X: List[List[float]], y: List[int], epochs: int = 10, lr: float = 0.05,
              momentum: float = 0.85, wd: float = 1e-3, batch_size: int = 8, seed: int = 1):
    W1, b1, W2, b2 = clone_mlp(m)
    vW1 = [[0.0] * NUM_FEATS for _ in range(HIDDEN_DIM)]
    vb1 = [0.0] * HIDDEN_DIM
    vW2 = [[0.0] * HIDDEN_DIM for _ in range(NUM_CLASSES)]
    vb2 = [0.0] * NUM_CLASSES
    r = random.Random(seed)
    idx = list(range(len(X)))

    for _ in range(epochs):
        r.shuffle(idx)
        for s in range(0, len(X), batch_size):
            batch = idx[s:s + batch_size]
            dW1 = [[0.0] * NUM_FEATS for _ in range(HIDDEN_DIM)]
            db1 = [0.0] * HIDDEN_DIM
            dW2 = [[0.0] * HIDDEN_DIM for _ in range(NUM_CLASSES)]
            db2 = [0.0] * NUM_CLASSES
            for bi in batch:
                x, gt = X[bi], y[bi]
                h, p = forward_mlp((W1, b1, W2, b2), x)
                dz = [p[c] - (1.0 if c == gt else 0.0) for c in range(NUM_CLASSES)]
                for c in range(NUM_CLASSES):
                    db2[c] += dz[c]
                    for j in range(HIDDEN_DIM):
                        dW2[c][j] += dz[c] * h[j]
                for j in range(HIDDEN_DIM):
                    if h[j] <= 0.0:
                        continue
                    dh = sum(W2[c][j] * dz[c] for c in range(NUM_CLASSES))
                    db1[j] += dh
                    for i in range(NUM_FEATS):
                        dW1[j][i] += dh * x[i]

            inv = 1.0 / len(batch)
            for c in range(NUM_CLASSES):
                vb2[c] = momentum * vb2[c] + lr * (db2[c] * inv)
                b2[c] -= vb2[c]
                for j in range(HIDDEN_DIM):
                    vW2[c][j] = momentum * vW2[c][j] + lr * (dW2[c][j] * inv + wd * W2[c][j])
                    W2[c][j] -= vW2[c][j]
            for j in range(HIDDEN_DIM):
                vb1[j] = momentum * vb1[j] + lr * (db1[j] * inv)
                b1[j] -= vb1[j]
                for i in range(NUM_FEATS):
                    vW1[j][i] = momentum * vW1[j][i] + lr * (dW1[j][i] * inv + wd * W1[j][i])
                    W1[j][i] -= vW1[j][i]
    return (W1, b1, W2, b2)


def fedavg_two(m1, n1: int, m2, n2: int):
    a1 = n1 / (n1 + n2)
    a2 = n2 / (n1 + n2)
    return (
        [[a1 * m1[0][j][i] + a2 * m2[0][j][i] for i in range(NUM_FEATS)] for j in range(HIDDEN_DIM)],
        [a1 * m1[1][j] + a2 * m2[1][j] for j in range(HIDDEN_DIM)],
        [[a1 * m1[2][c][j] + a2 * m2[2][c][j] for j in range(HIDDEN_DIM)] for c in range(NUM_CLASSES)],
        [a1 * m1[3][c] + a2 * m2[3][c] for c in range(NUM_CLASSES)],
    )


def main() -> None:
    Xa_tr, ya_tr = load_csv(os.path.join(RAW_DIR, "userA_board1_train.csv"))
    Xa_te, ya_te = load_csv(os.path.join(RAW_DIR, "userA_board1_test.csv"))
    Xb_tr, yb_tr = load_csv(os.path.join(RAW_DIR, "userB_board2_train.csv"))
    Xb_te, yb_te = load_csv(os.path.join(RAW_DIR, "userB_board2_test.csv"))

    results = []

    def record(method: str, note: str, pred_a: List[int], pred_b: List[int]):
        ma = compute_metrics(ya_te, pred_a)
        mb = compute_metrics(yb_te, pred_b)
        mean_acc = 0.5 * (ma["acc"] + mb["acc"])
        mean_f1 = 0.5 * (ma["f1"] + mb["f1"])
        mean_far = 0.5 * (ma["far"] + mb["far"])
        results.append({
            "method": method,
            "userA_acc_pct": f"{ma['acc']:.2f}",
            "userA_macro_f1": f"{ma['f1']:.4f}",
            "userA_far_pct": f"{ma['far']:.2f}",
            "userB_acc_pct": f"{mb['acc']:.2f}",
            "userB_macro_f1": f"{mb['f1']:.4f}",
            "userB_far_pct": f"{mb['far']:.2f}",
            "mean_acc_pct": f"{mean_acc:.2f}",
            "mean_macro_f1": f"{mean_f1:.4f}",
            "mean_far_pct": f"{mean_far:.2f}",
            "notes": note,
        })
        print(
            f"{method:34s} | A: {ma['acc']:5.1f}% (F1={ma['f1']:.3f}) | "
            f"B: {mb['acc']:5.1f}% (F1={mb['f1']:.3f}) | Mean: {mean_acc:5.1f}% (F1={mean_f1:.3f})"
        )

    print("=== FedGesture Baseline & Federated Comparison (n_train=100+100, n_test=50+50) ===")

    # 1. 1-NN baselines
    record("1-NN (Local A)", "Template matching on User A train",
           predict_1nn(Xa_tr, ya_tr, Xa_te), predict_1nn(Xa_tr, ya_tr, Xb_te))
    record("1-NN (Local B)", "Template matching on User B train",
           predict_1nn(Xb_tr, yb_tr, Xa_te), predict_1nn(Xb_tr, yb_tr, Xb_te))
    record("1-NN (Pooled A+B)", "Centralized template matching upper ref",
           predict_1nn(Xa_tr + Xb_tr, ya_tr + yb_tr, Xa_te), predict_1nn(Xa_tr + Xb_tr, ya_tr + yb_tr, Xb_te))

    # 2. Local MLP models
    m0 = init_mlp(42)
    mA = train_mlp(m0, Xa_tr, ya_tr, epochs=60, lr=0.05, seed=1)
    mB = train_mlp(m0, Xb_tr, yb_tr, epochs=60, lr=0.05, seed=1)
    record("Local MLP (Board 1 / User A)", "60 epochs on User A only",
           predict_mlp(mA, Xa_te), predict_mlp(mA, Xb_te))
    record("Local MLP (Board 2 / User B)", "60 epochs on User B only",
           predict_mlp(mB, Xa_te), predict_mlp(mB, Xb_te))

    # 3. FedAvg (R=5, E=10) — initial BLE setting
    mg5 = clone_mlp(m0)
    for r in range(1, 6):
        ma = train_mlp(mg5, Xa_tr, ya_tr, epochs=10, lr=0.05, seed=r * 10 + 1)
        mb = train_mlp(mg5, Xb_tr, yb_tr, epochs=10, lr=0.05, seed=r * 10 + 2)
        mg5 = fedavg_two(ma, len(Xa_tr), mb, len(Xb_tr))
    record("FedAvg MLP (R=5, E=10, lr=0.05)", "50 local epochs; high Client Drift",
           predict_mlp(mg5, Xa_te), predict_mlp(mg5, Xb_te))

    # 4. FedAvg (R=10, E=5) — mitigated Client Drift
    mg10 = clone_mlp(m0)
    for r in range(1, 11):
        ma = train_mlp(mg10, Xa_tr, ya_tr, epochs=5, lr=0.05, seed=r * 10 + 1)
        mb = train_mlp(mg10, Xb_tr, yb_tr, epochs=5, lr=0.05, seed=r * 10 + 2)
        mg10 = fedavg_two(ma, len(Xa_tr), mb, len(Xb_tr))
    record("FedAvg MLP (R=10, E=5, lr=0.05)", "50 local epochs; reduced Client Drift",
           predict_mlp(mg10, Xa_te), predict_mlp(mg10, Xb_te))

    # 5. Personalized FL (FedAvg R=5,E=10 + 5ep local fine-tune)
    m5_pa = train_mlp(mg5, Xa_tr, ya_tr, epochs=5, lr=0.02, seed=99)
    m5_pb = train_mlp(mg5, Xb_tr, yb_tr, epochs=5, lr=0.02, seed=99)
    record("FedAvg (R=5,E=10) + 5ep Fine-Tune", "Personalized local adaptation (lr=0.02)",
           predict_mlp(m5_pa, Xa_te), predict_mlp(m5_pb, Xb_te))

    # 6. Centralized upper bound
    mC = train_mlp(m0, Xa_tr + Xb_tr, ya_tr + yb_tr, epochs=60, lr=0.05, seed=1)
    record("Centralized MLP (Pooled A+B)", "Upper bound (raw data pooled on PC)",
           predict_mlp(mC, Xa_te), predict_mlp(mC, Xb_te))

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nSaved Report comparison table -> {OUT_CSV}")


if __name__ == "__main__":
    main()
