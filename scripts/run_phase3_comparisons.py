"""Matched development replay for the Ollama contingency configuration."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation import classification_metrics
from scripts.audit_phase3_candidates import keyed
from scripts.run_ollama_real_pilot import MODEL, MODEL_BLOB, normalize_label, ollama


def critique(row: dict, seed: int) -> dict:
    prompt = (
        "Check the candidate against only these facts and rules. "
        "False requires evidence of the explicit opposite. "
        "Use Unknown when neither the claim nor its opposite follows. "
        "Return only True, False, or Unknown.\n"
        f"Evidence: {row['evidence']}\nQuestion: {row['question']}\n"
        f"Candidate: {row['candidate']}"
    )
    result = ollama({"model": MODEL, "prompt": prompt, "stream": False,
                     "options": {"seed": seed, "temperature": 0, "num_predict": 3}})
    return {"prediction": normalize_label(result["response"]), "prompt": prompt,
            "tokens": result["prompt_eval_count"] + result["eval_count"],
            "latency_seconds": result["total_duration"] / 1e9}


def paired_accuracy(rows, left, right, seed):
    grouped = {}
    for row in rows:
        group = grouped.setdefault(row["theory_id"], [])
        group.append(int(row["predictions"][left] == row["gold"])
                     - int(row["predictions"][right] == row["gold"]))
    rng = np.random.default_rng(seed)
    groups = list(grouped.values())
    means = [np.mean([value for index in rng.integers(len(groups), size=len(groups))
                      for value in groups[index]]) for _ in range(1000)]
    return np.quantile(means, [0.025, 0.975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("results/phase3_candidates"))
    parser.add_argument("--output", type=Path, default=Path("results/runs/phase3_comparisons"))
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "critiques.jsonl"
    existing = keyed(checkpoint) if checkpoint.exists() else {}
    started = time.perf_counter()
    rows = []
    candidates = keyed(args.run / "inference.jsonl")
    for example_id, row in candidates.items():
        if row["split"] != "development":
            continue
        if example_id not in existing:
            revision = critique(row, args.seed)
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"example_id": example_id, **revision}) + "\n")
        else:
            revision = existing[example_id]
        # A tie retains the deterministic candidate. Recorded draws are reused without rerunning.
        votes = Counter([row["candidate"], *row["sampled_answers"]])
        plurality = votes.most_common(1)[0]
        vote = plurality[0] if plurality[1] >= 2 else row["candidate"]
        rows.append({"example_id": example_id, "theory_id": row["theory_id"],
                     "predictions": {"E01": row["candidate"], "E02": revision["prediction"],
                                     "E03_replay": vote, "E04": row["verifier"].title()},
                     "direct_tokens": row["input_tokens"] + row["output_tokens"],
                     "direct_latency": row["latency_seconds"], "critique_tokens": revision["tokens"],
                     "critique_latency": revision["latency_seconds"]})
    # Evaluation starts after every model call has completed.
    gold = keyed(args.run / "evaluation_labels.jsonl")
    for row in rows:
        row["gold"] = gold[row["example_id"]]["gold"]
    metrics = {}
    labels = [row["gold"] for row in rows]
    for name in rows[0]["predictions"]:
        predictions = [row["predictions"][name] for row in rows]
        metrics[name] = classification_metrics(labels, predictions)
        metrics[name]["accuracy_delta_ci95_vs_E01"] = paired_accuracy(rows, name, "E01", args.seed)
    metrics["E02"].update(
        corrected=sum(row["predictions"]["E01"] != row["gold"] == row["predictions"]["E02"] for row in rows),
        introduced=sum(row["predictions"]["E01"] == row["gold"] != row["predictions"]["E02"] for row in rows),
    )
    report = {
        "run_id": "phase3-ollama-development-comparisons", "stage": "development_pilot",
        "model_revision": MODEL_BLOB, "seed": args.seed, "n": len(rows), "metrics": metrics,
        "calls_per_case": {"E01": 1, "E02": 2, "E03_replay": 3, "E04": 0},
        "mean_direct_tokens": float(np.mean([row["direct_tokens"] for row in rows])),
        "mean_critique_tokens": float(np.mean([row["critique_tokens"] for row in rows])),
        "mean_direct_latency_seconds": float(np.mean([row["direct_latency"] for row in rows])),
        "mean_critique_latency_seconds": float(np.mean([row["critique_latency"] for row in rows])),
        "elapsed_seconds": time.perf_counter() - started,
        "warnings": [("E03 replays recorded samples with no sampled call telemetry. "
                      "Costs are not matched across E02 and E03."),
                     "The ProofWriter selector required verifier agreement before collection."],
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
