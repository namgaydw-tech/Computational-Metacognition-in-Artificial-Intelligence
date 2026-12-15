"""Train and compare correctness models without using evidence annotations as labels."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from calibration import LogisticCalibrator
from scripts.phase5_exact import DATA, LABELS, SEED, read, write
from scripts.train_phase3_monitors import metrics


def main():
    targets = {row["example_id"]: row["gold"] for row in read(DATA / "gold.jsonl")}
    verdicts = {row["example_id"]: row["verifier"] for row in read(DATA / "verified_evidence.jsonl")}
    source = read(DATA / "candidates.jsonl")
    features = []
    for row in source:
        probabilities = row["normalized_label_probabilities"]
        values = sorted(probabilities.values(), reverse=True)
        features.append({
            **{key: row[key] for key in ("example_id", "theory_id", "source", "split")},
            "correct": int(row["candidate"] == targets[row["example_id"]]),
            "max_confidence": probabilities[row["candidate"]], "confidence_margin": values[0] - values[1],
            "predictive_entropy": row["predictive_entropy"], "sample_agreement": row["sample_agreement"],
            "verifier_supports": int(row["candidate"] == verdicts[row["example_id"]]),
            "verifier_conflicts": int(verdicts[row["example_id"]] == "Conflict"),
        })
    write(DATA / "monitor_features.jsonl", features)
    calibration = [index for index, row in enumerate(source) if row["split"] == "calibration"]
    development = [index for index, row in enumerate(source) if row["split"] == "development"]
    logits = np.array([row["label_logits"] for row in source])
    gold = np.array([LABELS.index(targets[row["example_id"]]) for row in source])
    y = np.array([row["correct"] for row in features])

    def loss(log_temperature):
        scores = softmax(logits[calibration] / np.exp(log_temperature), axis=1)
        return -np.log(np.maximum(1e-15, scores[np.arange(len(scores)), gold[calibration]])).mean()

    temperature = float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))
    scaled = softmax(logits / temperature, axis=1).max(1)
    correctness = LogisticCalibrator().fit(scaled[calibration], y[calibration])
    calibrated = correctness.transform(scaled[development])
    maximum = softmax(logits, axis=1).max(1)[development]
    estimates = {"maximum": maximum, "temperature": scaled[development], "temperature_then_logistic": calibrated}
    rng = np.random.default_rng(SEED)
    # The data audit verifies that each development theory contributes exactly one case.
    indices = rng.integers(len(development), size=(1000, len(development)))
    paired = {}
    for name, probabilities in estimates.items():
        delta = (probabilities - y[development]) ** 2 - (maximum - y[development]) ** 2
        paired[name] = [float(value) for value in np.quantile(delta[indices].mean(axis=1), (0.025, 0.975))]
    report = {
        "run_id": "phase5-temperature-development", "calibration_count": len(calibration),
        "development_count": len(development), "temperature": temperature,
        "raw_multiclass_calibration_nll": float(loss(0)),
        "scaled_multiclass_calibration_nll": float(loss(np.log(temperature))),
        "MC_temperature": metrics(y[development], scaled[development]),
        "MC_temperature_then_correctness": metrics(y[development], calibrated),
        "paired_brier_delta_vs_max_95": paired,
    }
    out = Path("results/phase5")
    out.mkdir(parents=True, exist_ok=True)
    (out / "temperature.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
