"""Train genuine correctness estimators from observed model features."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import warnings
from collections import Counter
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from calibration import LogisticCalibrator
from evaluation import expected_calibration_error, risk_coverage_curve

INTERNAL = [
    "max_confidence", "confidence_margin", "predictive_entropy", "sample_agreement",
]
EXTERNAL = ["verifier_supports", "verifier_conflicts"]


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    required = {"train", "calibration", "development"}
    if required != {row["split"] for row in rows}:
        raise ValueError("Only train, calibration, and development rows are allowed and all are required")
    theory_splits = {}
    for row in rows:
        previous = theory_splits.setdefault(row["theory_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"theory leakage: {row['theory_id']}")
    for split in required:
        if len({row["correct"] for row in rows if row["split"] == split}) != 2:
            raise ValueError(f"split {split} lacks both correctness classes")
    return rows


def matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    return np.asarray([[row[name] for name in names] for row in rows], dtype=float)


def metrics(targets: np.ndarray, scores: np.ndarray) -> dict:
    predictions = (scores >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(targets, scores)),
        "auprc": float(average_precision_score(targets, scores)),
        "brier": float(brier_score_loss(targets, scores)),
        "ece_10": expected_calibration_error(targets, scores, 10),
        "accuracy_at_0.5": float(accuracy_score(targets, predictions)),
        "precision_at_0.5": float(precision_score(targets, predictions, zero_division=0)),
        "recall_at_0.5": float(recall_score(targets, predictions, zero_division=0)),
        "f1_at_0.5": float(f1_score(targets, predictions, zero_division=0)),
        "risk_coverage": risk_coverage_curve(targets, scores),
    }


def clustered_bootstrap(rows: list[dict], scores: np.ndarray, seed: int, draws: int = 500,
                        reference: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    theories = sorted({row["theory_id"] for row in rows})
    indices = {theory: [i for i, row in enumerate(rows) if row["theory_id"] == theory]
               for theory in theories}
    targets = np.asarray([row["correct"] for row in rows])
    values = []
    brier_deltas = []
    for _ in range(draws):
        sampled = rng.choice(theories, size=len(theories), replace=True)
        chosen = [index for theory in sampled for index in indices[theory]]
        if len(np.unique(targets[chosen])) < 2:
            continue
        y = targets[chosen]
        auc = roc_auc_score(y, scores[chosen])
        if reference is not None:
            auc -= roc_auc_score(y, reference[chosen])
            brier_deltas.append(brier_score_loss(y, scores[chosen]) - brier_score_loss(y, reference[chosen]))
        values.append(auc)
    result = {"draws": len(values), "auroc_ci95": np.quantile(values, (0.025, 0.975)).tolist()}
    if reference is not None:
        result["brier_ci95"] = np.quantile(brier_deltas, (0.025, 0.975)).tolist()
    return result


def reliability_plot(results: dict[str, tuple[np.ndarray, np.ndarray]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    axis.plot([0, 1], [0, 1], "--", color="black", linewidth=1, label="ideal")
    edges = np.linspace(0, 1, 6)
    for name, (targets, scores) in results.items():
        xs, ys = [], []
        for index in range(5):
            mask = (scores >= edges[index]) & (scores <= edges[index + 1] if index == 4
                                                else scores < edges[index + 1])
            if mask.any():
                xs.append(scores[mask].mean())
                ys.append(targets[mask].mean())
        axis.plot(xs, ys, marker="o", linewidth=1.2, label=name)
    axis.set(xlabel="Estimated probability of candidate correctness", ylabel="Observed correctness",
             xlim=(0, 1), ylim=(0, 1), title="Development reliability (preliminary)")
    axis.legend(fontsize=7)
    axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def learning_curves(models, train, development, seed: int, output: Path) -> dict:
    rng = np.random.default_rng(seed)
    theories = sorted({row["theory_id"] for row in train})
    targets = np.asarray([row["correct"] for row in development])
    curves = {}
    figure, axis = plt.subplots(figsize=(6.4, 4.3), dpi=180)
    for name, (model, features) in models.items():
        points = []
        for fraction in (0.25, 0.5, 0.75, 1.0):
            size = max(1, round(fraction * len(theories)))
            values = []
            for _ in range(5 if fraction < 1 else 1):
                chosen = set(rng.choice(theories, size=size, replace=False))
                subset = [row for row in train if row["theory_id"] in chosen]
                labels = [row["correct"] for row in subset]
                if len(set(labels)) < 2:
                    continue
                estimator = clone(model).fit(matrix(subset, features), labels)
                scores = estimator.predict_proba(matrix(development, features))[:, 1]
                values.append(float(roc_auc_score(targets, scores)))
            if values:
                points.append({"training_theories": size, "auroc": float(np.mean(values)),
                               "individual_auroc": values})
        curves[name] = points
        axis.plot([point["training_theories"] for point in points],
                  [point["auroc"] for point in points], marker="o", label=name)
    axis.set(xlabel="Training theories", ylabel="Development AUROC", ylim=(0, 1.04))
    axis.grid(alpha=0.2)
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)
    return curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/phase3_monitors"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/phase3_monitors"))
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--run-id", default="phase3-mc01-mc06-ollama-development")
    parser.add_argument("--paired-development", action="store_true")
    args = parser.parse_args()
    rows = load_rows(args.features)
    splits = {name: [row for row in rows if row["split"] == name]
              for name in ("train", "calibration", "development")}
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    y = {name: np.asarray([row["correct"] for row in split]) for name, split in splits.items()}
    scores = {}
    scores["MC01_confidence"] = np.asarray([row["max_confidence"]
                                             for row in splits["development"]])
    confidence_calibrator = LogisticCalibrator(args.seed).fit(
        [row["max_confidence"] for row in splits["calibration"]], y["calibration"]
    )
    scores["MC02_calibrated_confidence"] = confidence_calibrator.transform(
        [row["max_confidence"] for row in splits["development"]]
    )
    models = {
        "MC03_logistic_internal": (Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=args.seed)),
        ]), INTERNAL),
        "MC04_mlp_internal": (Pipeline([
            ("scale", StandardScaler()),
            ("model", MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000,
                                    early_stopping=False, random_state=args.seed)),
        ]), INTERNAL),
        "MC05_verifier_only": (Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=args.seed)),
        ]), EXTERNAL),
        "MC06_combined": (Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=args.seed)),
        ]), INTERNAL + EXTERNAL),
    }
    calibration_path = args.checkpoints / "MC02_calibrated_confidence.joblib"
    joblib.dump({"model": confidence_calibrator, "features": ["max_confidence"],
                 "seed": args.seed}, calibration_path)
    model_hashes = {"MC02_calibrated_confidence": hashlib.sha256(calibration_path.read_bytes()).hexdigest()}
    fit_warnings = {}
    for name, (model, feature_names) in models.items():
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always")
            model.fit(matrix(splits["train"], feature_names), y["train"])
        fit_warnings[name] = [str(warning.message) for warning in observed]
        scores[name] = model.predict_proba(matrix(splits["development"], feature_names))[:, 1]
        destination = args.checkpoints / f"{name}.joblib"
        joblib.dump({"model": model, "features": feature_names, "seed": args.seed}, destination)
        model_hashes[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
    report = {
        "run_id": args.run_id,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(), "os": platform.platform(),
        "warnings": fit_warnings,
        "stage": "preliminary_genuine_monitor_training", "final_test_used": False,
        "seed": args.seed, "feature_source_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
        "split_counts": {name: len(split) for name, split in splits.items()},
        "correctness_counts": {name: dict(Counter(map(str, y[name].tolist()))) for name in y},
        "models": {}, "model_hashes": model_hashes,
    }
    for name, model_scores in scores.items():
        report["models"][name] = metrics(y["development"], model_scores)
        report["models"][name]["clustered_bootstrap"] = clustered_bootstrap(
            splits["development"], model_scores, args.seed
        )
    if args.paired_development:
        pairs = (("MC02_calibrated_confidence", "MC01_confidence"),
                 ("MC03_logistic_internal", "MC02_calibrated_confidence"),
                 ("MC04_mlp_internal", "MC02_calibrated_confidence"),
                 ("MC06_combined", "MC05_verifier_only"))
        report["paired_theory_bootstrap_model_minus_reference"] = {
            f"{model}_minus_{reference}": clustered_bootstrap(
                splits["development"], scores[model], args.seed, reference=scores[reference])
            for model, reference in pairs
        }
    reliability_plot(
        {name: (y["development"], model_scores) for name, model_scores in scores.items()},
        args.output / "reliability_diagram.png",
    )
    report["learning_curves"] = learning_curves(
        models, splits["train"], splits["development"], args.seed,
        args.output / "learning_curves.png",
    )
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"split_counts": report["split_counts"],
                      "correctness_counts": report["correctness_counts"],
                      "metrics": {name: {key: value for key, value in result.items()
                                         if key in {"auroc", "auprc", "brier", "ece_10"}}
                                  for name, result in report["models"].items()}}, indent=2))


if __name__ == "__main__":
    main()
