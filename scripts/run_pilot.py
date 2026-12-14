"""Deterministic CPU plumbing pilot; not a Qwen experiment."""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from data.synthetic import SyntheticGenerator
from monitoring import features_from_probabilities
from training import CorrectnessEstimator


def git_value(*args: str) -> str:
    result = subprocess.run(["git", *args], text=True, capture_output=True, check=False)
    return result.stdout.strip() or "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/pilot"))
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--theories", type=int, default=120)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    examples = SyntheticGenerator(args.seed).generate(args.theories)
    rows = []
    for example in examples:
        # A deliberately imperfect synthetic first-order candidate supplies observable features.
        correct = rng.random() < (0.78 if example.label != "unknown" else 0.62)
        confidence = rng.uniform(0.55, 0.95) if correct else rng.uniform(0.36, 0.82)
        remainder = (1 - confidence) / 2
        samples = ["candidate"] * (4 if correct else 2) + ["other"] * (1 if correct else 3)
        feature = features_from_probabilities(
            [confidence, remainder, remainder], samples,
            evidence_available=example.label != "unknown", verifier_supports=correct,
            verifier_conflicts=example.label == "conflict",
        )
        rows.append((example.split, feature.vector(include_verifier=False), int(correct)))
    train_x = [x for split, x, _ in rows if split == "train"]
    train_y = [y for split, _, y in rows if split == "train"]
    dev_x = [x for split, x, _ in rows if split == "development"]
    dev_y = [y for split, _, y in rows if split == "development"]
    estimator = CorrectnessEstimator(args.seed).fit(train_x, train_y)
    metrics = estimator.evaluate(dev_x, dev_y)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "pilot", "scientific_claim": False, "run_id": f"pilot-{args.seed}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "seed": args.seed,
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_status": git_value("status", "--porcelain"), "python": platform.python_version(),
        "n_examples": len(examples), "train_n": len(train_y), "development_n": len(dev_y),
        "features_include_verifier": False, "metrics": metrics,
        "warning": "Synthetic first-order outputs validate training plumbing only; not a model result.",
    }
    (args.output / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

