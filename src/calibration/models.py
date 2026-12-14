"""Post-hoc calibration fitted only on an independent calibration partition."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class TemperatureScaler:
    """Scalar temperature selected by deterministic log-space NLL search."""

    def __init__(self) -> None:
        self.temperature = 1.0

    def fit(self, logits, labels) -> TemperatureScaler:
        values = np.asarray(logits, dtype=float)
        targets = np.asarray(labels, dtype=int)
        if values.ndim != 2 or len(values) != len(targets):
            raise ValueError("logits must be 2D and aligned with labels")
        candidates = np.exp(np.linspace(np.log(0.05), np.log(20.0), 2001))
        losses = []
        for temperature in candidates:
            probabilities = _softmax(values / temperature)
            losses.append(-np.log(np.clip(probabilities[np.arange(len(targets)), targets], 1e-12, 1)).mean())
        self.temperature = float(candidates[int(np.argmin(losses))])
        return self

    def transform(self, logits) -> np.ndarray:
        return _softmax(np.asarray(logits, dtype=float) / self.temperature)


class LogisticCalibrator:
    """Platt-style binary calibration for candidate-correctness scores."""

    def __init__(self, random_state: int = 20261208) -> None:
        self.model = LogisticRegression(random_state=random_state)

    def fit(self, scores, correctness) -> LogisticCalibrator:
        x = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(correctness, dtype=int)
        if len(np.unique(y)) != 2:
            raise ValueError("calibration requires both correctness classes")
        self.model.fit(x, y)
        return self

    def transform(self, scores) -> np.ndarray:
        x = np.asarray(scores, dtype=float).reshape(-1, 1)
        return self.model.predict_proba(x)[:, 1]
