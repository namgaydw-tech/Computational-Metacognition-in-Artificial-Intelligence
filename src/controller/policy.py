"""Original threshold-based controller; it has no access to gold labels."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    ANSWER = "ANSWER"
    RETRIEVE = "RETRIEVE"
    REVISE = "REVISE"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class PolicyConfig:
    answer_threshold: float = 0.75
    revise_threshold: float = 0.55
    max_retrievals: int = 1
    max_revisions: int = 1


@dataclass(frozen=True)
class PolicyState:
    estimated_correctness: float
    evidence_available: bool
    evidence_compatible: bool
    verifier_supports: bool
    verifier_conflicts: bool
    retrievals_used: int = 0
    revisions_used: int = 0


class ThresholdPolicy:
    def __init__(self, config: PolicyConfig = PolicyConfig()):
        if not 0 <= config.revise_threshold <= config.answer_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 <= revise <= answer <= 1")
        self.config = config

    def decide(self, state: PolicyState) -> Action:
        if not 0 <= state.estimated_correctness <= 1:
            raise ValueError("estimated correctness must lie in [0, 1]")
        if state.verifier_conflicts or not state.evidence_compatible:
            if state.revisions_used < self.config.max_revisions:
                return Action.REVISE
            return Action.ABSTAIN
        if not state.evidence_available and state.retrievals_used < self.config.max_retrievals:
            return Action.RETRIEVE
        if (state.estimated_correctness >= self.config.answer_threshold
                and (state.verifier_supports or not state.evidence_available)):
            return Action.ANSWER
        if (state.estimated_correctness < self.config.revise_threshold
                and state.revisions_used < self.config.max_revisions):
            return Action.REVISE
        return Action.ABSTAIN
