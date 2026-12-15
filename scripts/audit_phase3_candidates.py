"""Validate the recovered pilot and derive features from approved fields."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from scripts.collect_phase3_candidates import (
    load_exclusions,
    proofwriter_selection,
    synthetic_selection,
)
from scripts.run_ollama_real_pilot import LABELS, MODEL, MODEL_BLOB


def keyed(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    keyed_rows = {row["example_id"]: row for row in rows}
    if len(rows) != len(keyed_rows):
        raise ValueError(f"Duplicate sample ID in {path}")
    return keyed_rows


def audit(run: Path, dataset: Path, exclusion_file: Path, output: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    excluded = load_exclusions(exclusion_file)
    seed = manifest["seed"]
    expected = {
        row["example_id"]: row
        for row in proofwriter_selection(dataset, excluded, seed) + synthetic_selection(seed, excluded)
    }
    inference = keyed(run / "inference.jsonl")
    labels = keyed(run / "evaluation_labels.jsonl")
    if set(expected) != set(inference) or set(inference) != set(labels):
        raise ValueError("Missing, unexpected or unpaired pilot records")
    features = []
    confusion = Counter()
    unknown_by_group: dict[str, Counter] = {}
    disagreements = 0
    theory_splits = {}
    theory_ids = set()
    for example_id, row in inference.items():
        spec = expected[example_id]
        gold = labels[example_id]["gold"]
        if gold != spec["gold"] or labels[example_id]["split"] != spec["split"]:
            raise ValueError(f"Unexpected target at {example_id}")
        fields = ("theory_id", "evidence", "question", "split", "source", "depth")
        if any(row[field] != spec[field] for field in fields) or row["theory_id"] in excluded:
            raise ValueError(f"Unexpected or excluded theory at {example_id}")
        split = row["split"]
        theory_ids.add(row["theory_id"])
        if split == "test" or theory_splits.setdefault(row["theory_id"], split) != split:
            raise ValueError(f"Unsealed test or overlapping theory at {example_id}")
        if row["source"].startswith("ProofWriter"):
            context = " ".join(row["evidence"].lower().split())
            if theory_splits.setdefault(context, split) != split:
                raise ValueError(f"Cross-depth context overlap at {example_id}")
        if {"gold", "proof", "ground_truth"} & row.keys():
            raise ValueError(f"Prohibited inference field at {example_id}")
        if (row["model"], row["model_revision"], row["quantization"]) != (MODEL, MODEL_BLOB, "Q4_K_M"):
            raise ValueError(f"Inconsistent model at {example_id}")
        prompt = (
            "Answer with exactly one word: True, False, or Unknown.\n"
            f"Evidence: {row['evidence']}\nQuestion: {row['question']}"
        )
        if hashlib.sha256(prompt.encode()).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Prompt checksum differs at {example_id}")
        probabilities = row["normalized_label_probabilities"]
        raw = row["raw_label_probabilities"]
        if set(probabilities) != set(LABELS) or not math.isclose(sum(probabilities.values()), 1):
            raise ValueError(f"Invalid probability vector at {example_id}")
        for label in LABELS:
            if not math.isclose(raw[label], math.exp(row["label_log_probabilities"][label])):
                raise ValueError(f"Invalid raw probability at {example_id}")
            if not math.isclose(probabilities[label], raw[label] / sum(raw.values())):
                raise ValueError(f"Invalid normalization at {example_id}")
        samples = row["sampled_answers"]
        if len(samples) != 2:
            raise ValueError(f"Expected two agreement calls at {example_id}")
        agreement = max(Counter(samples).values()) / len(samples)
        if agreement != row["sampled_answer_agreement"]:
            raise ValueError(f"Invalid agreement at {example_id}")
        candidate = row["candidate"]
        verifier = spec["verifier"]
        if row["verifier"] != verifier:
            raise ValueError(f"Verifier result differs at {example_id}")
        confusion[(gold, candidate)] += 1
        for key in (
            f"{row['source']}/depth-{row['depth']}",
            f"explicit_negation={row['explicit_negation']}",
        ):
            group = unknown_by_group.setdefault(key, Counter())
            group["n"] += 1
            group["target_unknown"] += gold == "Unknown"
            group["predicted_unknown"] += candidate == "Unknown"
            group["correct_unknown"] += candidate == gold == "Unknown"
        disagreements += candidate != max(probabilities, key=probabilities.get)
        ordered = sorted(probabilities.values(), reverse=True)
        features.append({
            "example_id": example_id, "theory_id": row["theory_id"], "split": split,
            "source": row["source"], "correct": int(candidate == gold),
            "max_confidence": probabilities.get(candidate, 0.0),
            "confidence_margin": ordered[0] - ordered[1],
            "predictive_entropy": -sum(p * math.log(p) for p in ordered if p),
            "sample_agreement": agreement,
            "verifier_supports": int(verifier == candidate.lower()),
            "verifier_conflicts": int(verifier == "conflict"),
        })
    output.mkdir(parents=True, exist_ok=True)
    feature_file = output / "monitor_features.jsonl"
    feature_file.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in features),
                            encoding="utf-8")
    summary = {
        "rows": len(features), "theories": len(theory_ids), "model_revision": MODEL_BLOB,
        "source_counts": dict(Counter(row["source"] for row in inference.values())),
        "split_counts": dict(Counter(row["split"] for row in features)),
        "gold_counts": dict(Counter(row["gold"] for row in labels.values())),
        "confusion": {f"{gold}:{candidate}": count for (gold, candidate), count in confusion.items()},
        "candidate_argmax_disagreements": disagreements,
        "unknown_by_group": {name: dict(counts) for name, counts in unknown_by_group.items()},
        "excluded_legacy_fields": ["evidence_complete", "depth", "explicit_negation", "evidence_available"],
        "final_test_used": False,
        "sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            run / "inference.jsonl", run / "evaluation_labels.jsonl", feature_file,
        )},
    }
    (output / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("results/phase3_candidates"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, default=Path("results/phase2_ollama_pilot/inference.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/phase3_audited"))
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.dataset, args.exclusions, args.output), indent=2))
