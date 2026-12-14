from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CorrectnessEstimator:
    def __init__(self, random_state: int = 20261208):
        self.model = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(max_iter=1000, random_state=random_state)),
        ])

    def fit(self, features, targets) -> CorrectnessEstimator:
        self.model.fit(np.asarray(features), np.asarray(targets))
        return self

    def predict_proba(self, features) -> np.ndarray:
        return self.model.predict_proba(np.asarray(features))[:, 1]

    def evaluate(self, features, targets) -> dict[str, float]:
        targets = np.asarray(targets)
        scores = self.predict_proba(features)
        result = {"brier": float(brier_score_loss(targets, scores))}
        if len(np.unique(targets)) == 2:
            result.update(auroc=float(roc_auc_score(targets, scores)),
                          auprc=float(average_precision_score(targets, scores)))
        return result

