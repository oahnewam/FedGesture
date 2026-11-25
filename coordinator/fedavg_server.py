"""
Multi-board Federated Averaging (FedAvg) Coordinator over USB Serial.

Coordinates multiple Arduino Nano 33 BLE Sense nodes:
  1. Trigger local on-device training on each connected board.
  2. Pull flattened float32 model weights and local sample counts n_k.
  3. Compute sample-weighted FedAvg global weights.
  4. Push updated global weights back to all boards and log round metrics.

Usage (planned):
    python coordinator/fedavg_server.py --ports COM3 COM4 --rounds 5 --local-epochs 10
"""

import argparse
from typing import List, Tuple
import numpy as np


def fedavg(client_updates: List[Tuple[np.ndarray, int]]) -> np.ndarray:
    """Compute sample-count weighted average of client weight vectors."""
    total_samples = sum(n for _, n in client_updates)
    if total_samples <= 0:
        raise ValueError("Total sample count across clients must be positive.")
    global_weights = np.zeros_like(client_updates[0][0], dtype=np.float32)
    for weights, n_k in client_updates:
        global_weights += (n_k / total_samples) * weights.astype(np.float32)
    return global_weights


def main() -> None:
    parser = argparse.ArgumentParser(description="FedGesture FedAvg Coordinator")
    parser.add_argument("--ports", nargs="+", required=True, help="Serial ports of participating boards")
    parser.add_argument("--rounds", type=int, default=5, help="Number of federated rounds")
    parser.add_argument("--local-epochs", type=int, default=10, help="Local epochs per round")
    args = parser.parse_args()
    raise NotImplementedError(f"FedAvg server skeleton ready for ports {args.ports}.")


if __name__ == "__main__":
    main()
