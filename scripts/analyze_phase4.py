"""Fixed-coverage and fixed-revision-budget counterfactual replay of real predictions."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from evaluation import expected_calibration_error
from scripts.audit_phase3_candidates import keyed
from scripts.collect_phase4 import PRIOR, ROOT, sample, sha
from scripts.run_ollama_real_pilot import LABELS, MODEL_BLOB
from scripts.train_phase3_monitors import INTERNAL, matrix

PHASE3 = Path("results/runs/phase3_exclusion_corrected")
CHECKPOINTS = Path("checkpoints/phase3_monitors")


def choose(scores, budget, descending):
    direction = -1 if descending else 1
    return np.argsort(direction * np.asarray(scores), kind="stable")[:budget]


def feature_correlations(features):
    x = matrix(features, INTERNAL)
    varying = np.ptp(x, axis=0) > 0
    correlations = np.corrcoef(x[:, varying], rowvar=False)
    used = [name for name, keep in zip(INTERNAL, varying) if keep]
    return {"varying": used, "constant": [name for name in INTERNAL if name not in used],
            "matrix": np.asarray(correlations).tolist()}


def pilot_features(rows, targets):
    output = []
    for row in rows:
        probabilities = row["normalized_label_probabilities"]
        if (len(row["sampled_answers"]) != 2 or set(probabilities) != set(LABELS)
                or not np.isclose(sum(probabilities.values()), 1)
                or any(not 0 <= p <= 1 for p in probabilities.values())):
            raise ValueError(f"Invalid probability record {row['example_id']}")
        if {"gold", "proof", "ground_truth"} & row.keys():
            raise ValueError("Inference contains evaluation-only data")
        ordered = sorted(probabilities.values(), reverse=True)
        output.append({
            "correct": int(row["candidate"] == targets[row["example_id"]]["gold"]),
            "max_confidence": probabilities.get(row["candidate"], 0.0),
            "confidence_margin": ordered[0] - ordered[1],
            "predictive_entropy": row["predictive_entropy"],
            "sample_agreement": row["sampled_answer_agreement"],
            "verifier_supports": int(row["verifier"].title() == row["candidate"]),
            "verifier_conflicts": int(row["verifier"].title() == "Conflict"),
        })
    return output


def monitor_transfer(rows, targets):
    features = pilot_features(rows, targets)
    y = np.asarray([row["correct"] for row in features])
    report = {}
    for name in ("MC01_confidence", "MC02_calibrated_confidence", "MC03_logistic_internal",
                 "MC04_mlp_internal", "MC05_verifier_only", "MC06_combined"):
        if name == "MC01_confidence":
            predicted = np.array([row["max_confidence"] for row in features])
        else:
            artifact = joblib.load(CHECKPOINTS / f"{name}.joblib")
            x = matrix(features, artifact["features"])
            estimator = artifact["model"]
            predicted = estimator.transform(x[:, 0]) if name.startswith("MC02") else estimator.predict_proba(x)[:, 1]
        report[name] = {"auroc": float(roc_auc_score(y, predicted)) if len(set(y)) == 2 else None,
                        "auprc": float(average_precision_score(y, predicted)) if len(set(y)) == 2 else None,
                        "brier": float(brier_score_loss(y, predicted)),
                        "ece_10": expected_calibration_error(y, predicted, 10)}
    return report


def verify_completed_cohort(directory, fresh, targets, old_rows):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    planned = sample(ROOT, old_rows, manifest["per_cell"])
    if sha(" ".join(case["example_id"] for case, *_ in planned)) != manifest["selection_sha256"]:
        raise ValueError("Candidate selection does not reproduce")
    planned_by_id = {case["example_id"]: (case, gold) for case, gold, *_ in planned}
    if set(fresh) != set(planned_by_id) or set(fresh) != set(targets):
        raise ValueError("Finish the planned cohort before refitting the monitors")
    for key, row in fresh.items():
        case, gold = planned_by_id[key]
        if any(row[field] != value for field, value in case.items()) or targets[key]["gold"] != gold:
            raise ValueError(f"Unexpected candidate or target {key}")
        prompt = ("Answer with exactly one word: True, False, or Unknown.\n"
                  f"Evidence: {case['evidence']}\nQuestion: {case['question']}")
        if sha(prompt) != row["prompt_sha256"]:
            raise ValueError(f"Unexpected inference prompt {key}")
        raw = {label: math.exp(row["label_log_probabilities"][label]) for label in LABELS}
        total = sum(raw.values())
        if any(not math.isclose(raw[label], row["raw_label_probabilities"][label])
               or not math.isclose(raw[label] / total, row["normalized_label_probabilities"][label])
               for label in LABELS):
            raise ValueError(f"Unexpected label normalization {key}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", type=Path, default=Path("results/runs/phase4_cohort"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4"))
    parser.add_argument("--feature-output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inference = keyed(PHASE3 / "inference.jsonl")
    targets = keyed(PHASE3 / "evaluation_labels.jsonl")
    probes = keyed(Path("results/runs/phase3_comparisons/critiques.jsonl"))
    selected = sorted((row for row in inference.values() if row["split"] == "development"),
                      key=lambda row: row["example_id"])
    features = pilot_features(selected, targets)
    y = np.array([row["correct"] for row in features], dtype=bool)
    revised = [probes[row["example_id"]] for row in selected]
    after = np.array([revision["prediction"] == targets[row["example_id"]]["gold"]
                      for row, revision in zip(selected, revised)])
    artifact = joblib.load(CHECKPOINTS / "MC03_logistic_internal.joblib")
    scores = artifact["model"].predict_proba(matrix(features, INTERNAL))[:, 1]
    raw = np.array([feature["max_confidence"] for feature in features])
    verifier = np.array([feature["verifier_supports"] for feature in features])
    rng = np.random.default_rng(20261215)
    budget = len(selected) // 2

    def compare(signal):
        covered = choose(signal, budget, True)
        actions = choose(signal, budget, False)
        result = y.copy()
        result[actions] = after[actions]
        return {
            "selective_error": float(1 - y[covered].mean()),
            "accuracy_with_revision": float(result.mean()),
            "corrected": int((~y[actions] & after[actions]).sum()),
            "introduced": int((y[actions] & ~after[actions]).sum()),
            "revision_tokens": sum(revised[index]["tokens"] for index in actions),
        }

    treatments = {"internal": scores, "confidence": raw, "removed": np.zeros(len(y)),
                  "inverted": 1 - scores, "verifier_only": verifier}
    comparisons = {name: compare(signal) for name, signal in treatments.items()}
    shuffled = [compare(rng.permutation(scores)) for _ in range(1000)]
    comparisons["shuffled"] = {
        key: {"mean": float(np.mean([row[key] for row in shuffled])),
              "central_95_percent": np.quantile([row[key] for row in shuffled], [0.025, 0.975]).tolist()}
        for key in shuffled[0]
    }
    clusters = {}
    for index, row in enumerate(selected):
        clusters.setdefault(row["theory_id"], []).append(index)
    groups = list(clusters.values())
    deviations = []
    for _ in range(1000):
        indices = np.asarray([index for group in rng.integers(len(groups), size=len(groups))
                              for index in groups[group]])
        size = len(indices) // 2
        retained_internal = indices[choose(scores[indices], size, True)]
        retained_confidence = indices[choose(raw[indices], size, True)]
        deviations.append(float(y[retained_confidence].mean() - y[retained_internal].mean()))
    taxonomy = Counter()
    for before, now, row, revision in zip(y, after, selected, revised):
        gold = targets[row["example_id"]]["gold"]
        changed = row["candidate"] != revision["prediction"]
        taxonomy["introduced"] += bool(before and not now)
        taxonomy["corrected"] += bool(not before and now)
        taxonomy["unchanged_wrong"] += bool(not changed and not before)
        taxonomy["unchanged_correct"] += bool(not changed and before)
        taxonomy["wrong_to_different_wrong"] += bool(changed and not before and not now)
        taxonomy["lost_correct_unknown"] += bool(before and not now and gold == "Unknown")
    report = {
        "run_id": "phase4-phase3-development-replay", "seed": 20261215, "n": len(y),
        "theories": len({row["theory_id"] for row in selected}),
        "fixed_coverage_cases": budget, "fixed_revision_calls": budget, "comparisons": comparisons,
        "paired_theory_bootstrap_internal_minus_confidence_error_ci95":
            np.quantile(deviations, [0.025, 0.975]).tolist(),
        "unconditional_revision": dict(taxonomy),
        "internal_feature_correlations": feature_correlations(features),
        "limitations": ["Shared replay on previously inspected development outcomes",
                        "Verifier-selected Phase III cohort", "Equal call counts, measured tokens differ",
                        "Missing rationale and post-revision confidence prevent coding those categories"],
        "source_hashes": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            PHASE3 / "inference.jsonl", PHASE3 / "evaluation_labels.jsonl",
            Path("results/runs/phase3_comparisons/critiques.jsonl"),
        )},
    }
    if (args.fresh / "inference.jsonl").is_file():
        fresh = keyed(args.fresh / "inference.jsonl")
        fresh_targets = keyed(args.fresh / "labels.jsonl")
        holdout = [row for row in fresh.values() if row["split"] == "development"]
        old_rows = [row for path in PRIOR for row in keyed(path).values()]
        prior = {row["theory_id"] for row in old_rows}
        if len({row["theory_id"] for row in fresh.values()}) != len(fresh) or any(
            row["theory_id"] in prior or row["split"] == "test" or row["revision"] != MODEL_BLOB
            for row in fresh.values()
        ):
            raise ValueError("Fresh cohort contains overlapping or repeated theories")
        checked_features = pilot_features(list(fresh.values()), fresh_targets)
        report["fresh"] = {
            "completed": len(fresh), "labeled": len(fresh_targets),
            "splits": dict(Counter(row["split"] for row in fresh.values())),
            "sources": dict(Counter(row["source"] for row in fresh.values())),
            "verifier_disagrees": sum(row["verifier"] not in ("Unavailable", fresh_targets[key]["gold"])
                                      for key, row in fresh.items()),
            "verifier_unavailable": sum(row["verifier"] == "Unavailable" for row in fresh.values()),
            "verifier_unknown": sum(row["verifier"] == "Unknown" for row in fresh.values()),
            "completed_gold_counts": dict(Counter(fresh_targets[key]["gold"] for key in fresh)),
            "hashes": {name: hashlib.sha256((args.fresh / name).read_bytes()).hexdigest()
                       for name in ("inference.jsonl", "labels.jsonl", "manifest.json")},
            "transfer": monitor_transfer(holdout, fresh_targets) if holdout else None,
        }
        if args.feature_output:
            verify_completed_cohort(args.fresh, fresh, fresh_targets, old_rows)
            report["fresh"]["complete_audit_passed"] = True
            args.feature_output.parent.mkdir(parents=True, exist_ok=True)
            with args.feature_output.open("w", encoding="utf-8") as output:
                for row, features in zip(fresh.values(), checked_features):
                    identifiers = {key: row[key] for key in ("example_id", "theory_id", "source", "split")}
                    output.write(json.dumps({**identifiers, **features}, sort_keys=True) + "\n")
    (args.output / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
