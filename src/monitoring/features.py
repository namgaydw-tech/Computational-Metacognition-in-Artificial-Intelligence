from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import log


def entropy(probabilities: Sequence[float]) -> float:
    return -sum(p * log(p) for p in probabilities if p > 0)


def agreement(samples: Sequence[str]) -> float:
    if not samples:
        raise ValueError("agreement requires at least one sample")
    return max(samples.count(value) for value in set(samples)) / len(samples)


@dataclass(frozen=True)
class MonitorFeatures:
    max_confidence: float
    predictive_entropy: float
    confidence_margin: float
    sample_agreement: float
    evidence_available: float
    evidence_compatible: float
    verifier_supports: float
    verifier_conflicts: float

    def vector(self, include_verifier: bool = True) -> list[float]:
        base = [self.max_confidence, self.predictive_entropy, self.confidence_margin,
                self.sample_agreement, self.evidence_available, self.evidence_compatible]
        return base + [self.verifier_supports, self.verifier_conflicts] if include_verifier else base


def features_from_probabilities(
    probabilities: Sequence[float], samples: Sequence[str], evidence_available: bool = False,
    evidence_compatible: bool = False, verifier_supports: bool = False,
    verifier_conflicts: bool = False,
) -> MonitorFeatures:
    if len(probabilities) < 2 or abs(sum(probabilities) - 1.0) > 1e-6:
        raise ValueError("probabilities must contain >=2 values and sum to one")
    ordered = sorted(probabilities, reverse=True)
    return MonitorFeatures(
        max_confidence=ordered[0], predictive_entropy=entropy(probabilities),
        confidence_margin=ordered[0] - ordered[1], sample_agreement=agreement(samples),
        evidence_available=float(evidence_available), evidence_compatible=float(evidence_compatible),
        verifier_supports=float(verifier_supports), verifier_conflicts=float(verifier_conflicts),
    )

