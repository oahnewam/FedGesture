"""
Offline evaluation & baseline comparison for Final Report:
  - Baseline 1: 1-NN template matching (Euclidean distance on 36-D features)
  - Baseline 2: Independently trained local models (cross-user evaluation)
  - Method:     FedAvg global model (+ optional local few-shot personalization)
  - Upper bound: Centralized MLP trained on pooled data
"""


def main() -> None:
    raise NotImplementedError("Baseline evaluation skeleton — run after collecting session CSVs.")


if __name__ == "__main__":
    main()
