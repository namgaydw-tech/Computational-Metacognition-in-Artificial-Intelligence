"""Aggregate development performance using paired case and training-seed resampling."""
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from scripts.phase5_exact import DATA, LABELS, read
from scripts.phase6_score import RUNS, VARIANTS
from scripts.train_phase3_monitors import expected_calibration_error
from scripts.train_qlora import file_hash

SEEDS = ("20261218", "20261219", "20261220")
OUT = Path("results/phase6")


def binary(y, p):
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p)
    positive = y.sum()
    negative = len(y) - positive
    pred = p >= 0.5
    sensitivity = float(pred[y].mean()) if positive else None
    specificity = float((~pred[~y]).mean()) if negative else None
    return {
        "n": len(y), "correct": int((pred == y).sum()), "prevalence": float(y.mean()),
        "majority_accuracy": float(max(y.mean(), 1 - y.mean())),
        "predicted_correct_fraction_at_0_5": float(pred.mean()),
        "mean_estimated_correctness": float(p.mean()),
        "balanced_accuracy": (sensitivity + specificity) / 2 if positive and negative else None,
        "sensitivity": sensitivity, "specificity": specificity,
        "auroc": float(roc_auc_score(y, p)) if positive and negative else None,
        "auprc": float(average_precision_score(y, p)) if positive and negative else None,
        "brier": float(brier_score_loss(y, p)), "ece_10": expected_calibration_error(y, p, 10),
    }


def matched_review(rows, y):
    pairs = []
    for label in LABELS:
        positive = [i for i, row in enumerate(rows) if y[i] and row["candidate"] == label]
        negative = {i for i, row in enumerate(rows) if not y[i] and row["candidate"] == label}
        for i in sorted(positive, key=lambda j: rows[j]["label_confidence"], reverse=True):
            if not negative:
                break
            index = min(negative, key=lambda j: (abs(rows[j]["label_confidence"] - rows[i]["label_confidence"]), j))
            difference = abs(rows[index]["label_confidence"] - rows[i]["label_confidence"])
            if difference <= 0.05:
                pairs.append((i, index, difference))
                negative.remove(index)
    selected = [i for positive, negative, _ in pairs for i in (positive, negative)]
    return {"pairs": len(pairs), "caliper": 0.05,
            "max_confidence_difference": max((p[2] for p in pairs), default=None),
            "metrics": binary([y[i] for i in selected], [rows[i]["p_correct"] for i in selected])
            if selected else None}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    packets = [r for r in read(DATA / "inputs_inference.jsonl") if r["split"] == "development"]
    keys = [r["example_id"] for r in packets]
    gold = {r["example_id"]: r["gold"] for r in read(DATA / "gold.jsonl")}
    truth = np.array([gold[key] for key in keys])
    if len({r["theory_id"] for r in packets}) != len(keys):
        raise ValueError("The paired bootstrap assumes one observation per theory")
    depths = [r.get("depth_folder", "synthetic") for r in packets]
    runs = {}
    outcomes = {}
    calibration = {}
    for seed in ("historical", *SEEDS):
        root = RUNS / f"scores-{seed}"
        if not (root / "manifest.json").is_file():
            continue
        report = {"manifest": json.loads((root / "manifest.json").read_text(encoding="utf-8")),
                  "model_metrics": {}}
        outcomes[seed] = {}
        for variant in ("FT00", *VARIANTS):
            reason = read(root / f"reason-{variant}.jsonl")
            if [r["example_id"] for r in reason] != keys:
                raise ValueError("Development theory order changed")
            predicted = np.array([r["candidate"] for r in reason])
            correct = predicted == truth
            generation = [i for i, row in enumerate(reason) if "generated" in row]
            report["model_metrics"][variant] = {
                "reasoning_correct": int(correct.sum()), "reasoning_n": len(keys),
                "confusion": dict(Counter(f"{expected}->{actual}" for expected, actual in zip(truth, predicted))),
                "depth_correct_and_total": {
                    str(depth): [sum(bool(correct[i]) for i in range(len(keys)) if depths[i] == depth),
                                 depths.count(depth)] for depth in sorted(set(depths), key=str)
                },
                "reasoning_free_generation": {
                    "n": len(generation), "correct": sum(reason[i]["generated"] == truth[i] for i in generation),
                    "unparsed": sum(reason[i]["generated"] is None for i in generation),
                },
                "review": {},
            }
            for path in sorted(root.glob(f"review-{variant}--*.jsonl")):
                producer = path.stem.split("--", 1)[1]
                rows = read(path)
                if [r["example_id"] for r in rows] != keys:
                    raise ValueError("Review rows are not paired with the same theories")
                y = np.array([row["candidate"] == target for row, target in zip(rows, truth)])
                probabilities = np.array([row["p_correct"] for row in rows])
                review = binary(y, probabilities)
                groups = [idx for idx, row in enumerate(rows) if "generated" in row]
                if groups:
                    review["free_generation"] = {
                        "n": len(groups),
                        "correct": sum(rows[i]["generated"] == ("Correct" if y[i] else "Incorrect") for i in groups),
                        "unparsed": sum(rows[i]["generated"] is None for i in groups),
                    }
                review["confidence_matched"] = matched_review(rows, y)
                review["by_depth"] = {
                    str(depth): binary(y[np.asarray(depths) == str(depth)],
                                       probabilities[np.asarray(depths) == str(depth)])
                    for depth in sorted(set(depths), key=str)
                }
                review["candidate_confidence_bins"] = []
                for low, high in zip((0, 0.5, 0.7, 0.9), (0.5, 0.7, 0.9, 1.00001)):
                    mask = np.array([low <= r["label_confidence"] < high for r in rows])
                    if mask.any():
                        review["candidate_confidence_bins"].append({"interval": [low, high],
                                                                    **binary(y[mask], probabilities[mask])})
                report["model_metrics"][variant]["review"][producer] = review
                if producer == "archived_frozen":
                    assessment_correct = np.array([r["judged_correct"] for r in rows]) == y
                    outcomes[seed][variant] = np.stack([correct, assessment_correct])
                    if seed != "historical":
                        calibration.setdefault(variant, []).append((y, probabilities))
        runs[seed] = report
    seeds = [seed for seed in SEEDS if seed in runs]
    paired = {}
    descriptive = {}
    if seeds:
        rng = np.random.default_rng(20261221)
        case_draws = rng.integers(len(keys), size=(2000, len(keys)))
        seed_draws = rng.integers(len(seeds), size=(2000, len(seeds)))
        x = {v: np.asarray([outcomes[seed][v] for seed in seeds], dtype=float) for v in ("FT00", *VARIANTS)}
        for variant, values in x.items():
            review = [runs[seed]["model_metrics"][variant]["review"]["archived_frozen"] for seed in seeds]
            descriptive[variant] = {"seed_by_task_accuracy": values.mean(axis=2).tolist(),
                                    "mean_accuracy_by_task": values.mean(axis=(0, 2)).tolist(),
                                    "seed_sd_by_task": values.mean(axis=2).std(axis=0, ddof=1).tolist()
                                    if len(seeds) > 1 else None,
                                    "mean_review_metrics": {
                                        key: float(np.mean([row[key] for row in review]))
                                        for key in ("balanced_accuracy", "sensitivity", "specificity",
                                                    "auroc", "auprc", "brier", "ece_10")
                                    }}
        for name, delta in (
            ("reasoning_specialist_minus_review_specialist", x["FT01-V2"][:, 0] - x["FT02-V2"][:, 0]),
            ("review_specialist_minus_reasoning_specialist", x["FT02-V2"][:, 1] - x["FT01-V2"][:, 1]),
            ("specialization_interaction", x["FT01-V2"][:, 0] - x["FT02-V2"][:, 0]
             + x["FT02-V2"][:, 1] - x["FT01-V2"][:, 1]),
            ("joint_minus_reasoning_specialist_reasoning", x["FT03"][:, 0] - x["FT01-V2"][:, 0]),
            ("joint_minus_review_specialist_review", x["FT03"][:, 1] - x["FT02-V2"][:, 1]),
        ):
            estimates = np.array([delta[np.ix_(sd, cd)].mean() for sd, cd in zip(seed_draws, case_draws)])
            paired[name] = {"effect": float(delta.mean()), "two_way_bootstrap_ci95": np.quantile(
                estimates, [0.025, 0.975]).tolist(),
                "seed_effects": delta.mean(axis=1).tolist(),
                "within_seed_exact_mcnemar_p": [
                    float(binomtest(int((d == 1).sum()), int((d != 0).sum()), 0.5).pvalue)
                    if (d != 0).any() else 1.0 for d in delta] if name != "specialization_interaction" else None}
        families = [part for part in paired.values() if part["within_seed_exact_mcnemar_p"] is not None]
        for part in families:
            part["within_seed_holm_mcnemar_p"] = [None] * len(seeds)
        for i in range(len(seeds)):
            ordered = sorted(families, key=lambda item: item["within_seed_exact_mcnemar_p"][i])
            adjusted = 0.0
            for rank, part in enumerate(ordered):
                adjusted = min(1.0, max(adjusted, (len(ordered) - rank) * part["within_seed_exact_mcnemar_p"][i]))
                part["within_seed_holm_mcnemar_p"][i] = adjusted
        figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
        for variant, values in calibration.items():
            y, p = (np.concatenate(array) for array in zip(*values))
            bins = [((p >= lo) & (p < (hi if hi < 1 else 1.00001)))
                    for lo, hi in zip(np.linspace(0, .9, 10), np.linspace(.1, 1, 10))]
            grouped = [(float(p[b].mean()), float(y[b].mean())) for b in bins if b.any()]
            axis.plot(*zip(*grouped), marker="o", label=variant)
        axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
        axis.set(xlabel="Predicted candidate correctness", ylabel="Observed correctness", xlim=(0, 1), ylim=(0, 1))
        axis.legend(frameon=False)
        figure.savefig(OUT / "review_reliability.png", dpi=180)
        plt.close(figure)
    report = {"run_id": "phase6-development-paired-statistics", "test_opened": False, "n_theories": len(keys),
              "seeds_complete": seeds, "summary": descriptive, "paired": paired, "runs": runs,
              "development_packet_sha256": file_hash(DATA / "inputs_inference.jsonl")}
    (OUT / "paired_development.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
