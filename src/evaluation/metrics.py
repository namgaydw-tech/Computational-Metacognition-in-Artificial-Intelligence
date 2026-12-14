from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def expected_calibration_error(correctness, probabilities, n_bins: int = 10) -> float:
    y = np.asarray(correctness, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or n_bins < 1 or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid correctness/probability inputs")
    edges = np.linspace(0, 1, n_bins + 1)
    total = len(y)
    ece = 0.0
    for index in range(n_bins):
        right_closed = index == n_bins - 1
        mask = (p >= edges[index]) & ((p <= edges[index + 1]) if right_closed else (p < edges[index + 1]))
        if mask.any():
            ece += mask.sum() / total * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def risk_coverage_curve(correctness, probabilities) -> list[dict[str, float]]:
    y = np.asarray(correctness, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or not len(y):
        raise ValueError("nonempty aligned inputs required")
    order = np.argsort(-p, kind="stable")
    ordered = y[order]
    return [
        {"coverage": k / len(y), "risk": float(1 - ordered[:k].mean()),
         "threshold": float(p[order[k - 1]])}
        for k in range(1, len(y) + 1)
    ]


def classification_metrics(gold, predicted) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, average="macro", zero_division=0)),
    }
