"""Diagnostic replay of previously changed E02 answers with class-token log probabilities."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from scripts.analyze_phase4 import PHASE3
from scripts.audit_phase3_candidates import keyed
from scripts.run_ollama_real_pilot import LABELS, MODEL, MODEL_BLOB, normalize_label, ollama


def audit():
    direct = keyed(PHASE3 / "inference.jsonl")
    truth = keyed(PHASE3 / "evaluation_labels.jsonl")
    critiques = keyed(Path("results/runs/phase3_comparisons/critiques.jsonl"))
    records = []
    for key, previous in critiques.items():
        candidate = direct[key]["candidate"]
        if candidate == previous["prediction"]:
            continue
        response = ollama({
            "model": MODEL, "prompt": previous["prompt"], "stream": False, "logprobs": True,
            "top_logprobs": 20, "options": {"seed": 20261208, "temperature": 0, "num_predict": 3},
        })
        parsed = normalize_label(response["response"])
        first = response.get("logprobs", [])
        logs = {row["token"]: row["logprob"] for row in first[0]["top_logprobs"]} if first else {}
        normalization = sum(math.exp(logs[label]) for label in LABELS if label in logs)
        confidence = math.exp(logs[parsed]) / normalization if all(label in logs for label in LABELS) \
            and parsed in LABELS else None
        records.append({"example_id": key, "first_answer": candidate, "revision": parsed,
                        "matches_saved": parsed == previous["prediction"],
                        "canonical_label_confidence": confidence,
                        "sha256_prompt": hashlib.sha256(previous["prompt"].encode()).hexdigest(),
                        "tokens": response["prompt_eval_count"] + response["eval_count"]})
    groups = Counter()
    for row in records:
        key = row["example_id"]
        gold = truth[key]["gold"]
        introduced = row["first_answer"] == gold != row["revision"]
        groups["reproduced_saved_revision"] += row["matches_saved"]
        groups["introduced_error"] += introduced
        groups["introduced_error_with_confidence_at_least_0.8"] += (
            introduced and row["canonical_label_confidence"] is not None
            and row["canonical_label_confidence"] >= 0.8
        )
        groups["corrected_error"] += row["first_answer"] != gold == row["revision"]
        groups["unknown_cases_revised_to_an_assertion"] += (
            gold == "Unknown" and row["revision"] in {"True", "False"}
        )
    return {"run_id": "phase4-e02-changed-case-diagnostic", "stage": "outcome-selected_diagnostic",
            "model_revision": MODEL_BLOB, "seed": 20261208, "n": len(records),
            "counts": dict(groups), "records": records}


if __name__ == "__main__":
    result = audit()
    out = Path("results/runs/phase4_critique")
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostic.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["counts"], indent=2))
