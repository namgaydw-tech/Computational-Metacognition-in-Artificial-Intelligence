"""Train a lightweight action controller from a disclosed controlled cost environment."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from controller import Action, PolicyState, ThresholdPolicy

ACTIONS = [action.value for action in Action]


@dataclass(frozen=True)
class ControlledState:
    estimated_correctness: float
    evidence_available: int
    verifier_supports: int
    verifier_conflicts: int
    retrievals_remaining: int
    revisions_remaining: int
    previous_action: int

    def vector(self) -> list[float]:
        return list(asdict(self).values())


def action_losses(state: ControlledState) -> dict[str, float]:
    p = state.estimated_correctness
    answer = 1 - p + 0.5 * state.verifier_conflicts + 0.12 * (1 - state.evidence_available)
    retrieve = float("inf")
    if state.retrievals_remaining:
        gain = 0.28 if not state.evidence_available else 0.04
        retrieve = 0.08 + 1 - min(0.98, p + gain)
    revise = float("inf")
    if state.revisions_remaining:
        gain = 0.22 if state.verifier_conflicts or p < 0.6 else -0.03
        revise = 0.12 + 1 - min(0.96, max(0.02, p + gain))
    abstain = 0.25
    return {Action.ANSWER.value: answer, Action.RETRIEVE.value: retrieve,
            Action.REVISE.value: revise, Action.ABSTAIN.value: abstain}


def oracle_action(state: ControlledState) -> str:
    losses = action_losses(state)
    return min(ACTIONS, key=lambda action: (losses[action], ACTIONS.index(action)))


def generate_states(seed: int, count: int) -> list[ControlledState]:
    rng = np.random.default_rng(seed)
    return [
        ControlledState(
            estimated_correctness=float(rng.uniform(0.02, 0.98)),
            evidence_available=int(rng.integers(0, 2)),
            verifier_supports=int(rng.integers(0, 2)),
            verifier_conflicts=int(rng.integers(0, 2)),
            retrievals_remaining=int(rng.integers(0, 2)),
            revisions_remaining=int(rng.integers(0, 2)),
            previous_action=int(rng.integers(0, 5)),
        ) for _ in range(count)
    ]


def threshold_action(state: ControlledState) -> str:
    policy_state = PolicyState(
        estimated_correctness=state.estimated_correctness,
        evidence_available=bool(state.evidence_available), evidence_compatible=True,
        verifier_supports=bool(state.verifier_supports),
        verifier_conflicts=bool(state.verifier_conflicts),
        retrievals_used=1 - state.retrievals_remaining,
        revisions_used=1 - state.revisions_remaining,
    )
    return ThresholdPolicy().decide(policy_state).value


def regret(states: list[ControlledState], actions: list[str]) -> float:
    values = []
    for state, action in zip(states, actions):
        losses = action_losses(state)
        values.append(losses[action] - min(losses.values()))
    return float(np.mean(values))


def masked_predictions(model: Pipeline, states: list[ControlledState]) -> list[str]:
    probabilities = model.predict_proba(np.asarray([state.vector() for state in states]))
    classes = model.classes_.tolist()
    predictions = []
    for state, row in zip(states, probabilities):
        exhausted = set()
        if not state.retrievals_remaining:
            exhausted.add(Action.RETRIEVE.value)
        if not state.revisions_remaining:
            exhausted.add(Action.REVISE.value)
        permitted = [index for index, action in enumerate(classes) if action not in exhausted]
        predictions.append(classes[max(permitted, key=lambda index: row[index])])
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase3_controller"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/phase3_controller"))
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    train, development, test = (
        generate_states(args.seed + offset, count) for offset, count in ((0, 6000), (1, 1500), (2, 1500))
    )
    x_train = np.asarray([state.vector() for state in train])
    y_train = [oracle_action(state) for state in train]
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000,
                                early_stopping=True, random_state=args.seed)),
    ])
    model.fit(x_train, y_train)
    predicted = masked_predictions(model, test)
    fixed = [threshold_action(state) for state in test]
    gold = [oracle_action(state) for state in test]
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoints / "learned_controller.joblib"
    joblib.dump({"model": model, "actions": ACTIONS, "seed": args.seed,
                 "cost_definition": "scripts/train_phase3_controller.py:action_losses"}, checkpoint)
    report = {
        "stage": "controlled_action_model_training", "seed": args.seed,
        "train_states": len(train), "development_states": len(development),
        "test_states": len(test), "features": list(asdict(train[0]).keys()),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "learned": {"oracle_action_accuracy": float(accuracy_score(gold, predicted)),
                    "mean_utility_regret": regret(test, predicted),
                    "confusion_matrix": confusion_matrix(gold, predicted, labels=ACTIONS).tolist()},
        "fixed_threshold": {"oracle_action_accuracy": float(accuracy_score(gold, fixed)),
                            "mean_utility_regret": regret(test, fixed)},
        "interpretation": "Supervision derives from the disclosed cost environment, not hidden test labels.",
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
