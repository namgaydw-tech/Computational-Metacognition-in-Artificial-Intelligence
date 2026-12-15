"""Real, frozen, quantized Qwen contingency pilot via Ollama.

This is not a substitute for the exact Hugging Face precision baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from data.proofwriter_logic import verify_question
from data.synthetic import SyntheticGenerator
from evaluation import classification_metrics, expected_calibration_error, risk_coverage_curve

LABELS = ("True", "False", "Unknown")
MODEL = "qwen2.5:1.5b-instruct-q4_K_M"
MODEL_BLOB = "sha256-183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4"


def ollama(payload: dict) -> dict:
    request = urllib.request.Request(
        "http://localhost:11434/api/generate", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def gpu_memory_mib() -> int | None:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    try:
        return int(result.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def normalize_label(text: str) -> str:
    lowered = text.strip().lower()
    return next((label for label in LABELS if lowered.startswith(label.lower())), "Unparsed")


def infer(prompt: str, agreement_samples: int) -> dict:
    memory_before = gpu_memory_mib()
    response = ollama({
        "model": MODEL, "prompt": prompt, "stream": False, "logprobs": True,
        "top_logprobs": 20,
        "options": {"temperature": 0, "num_predict": 3, "seed": 20261208},
    })
    first = response["logprobs"][0]["top_logprobs"]
    lookup = {entry["token"]: float(entry["logprob"]) for entry in first}
    if not all(label in lookup for label in LABELS):
        raise RuntimeError(f"candidate labels absent from top logprobs: {lookup.keys()}")
    log_probs = {label: lookup[label] for label in LABELS}
    raw = {label: math.exp(value) for label, value in log_probs.items()}
    normalizer = sum(raw.values())
    normalized = {label: value / normalizer for label, value in raw.items()}
    samples = []
    for index in range(agreement_samples):
        sampled = ollama({
            "model": MODEL, "prompt": prompt, "stream": False,
            "options": {"temperature": 0.7, "num_predict": 3, "seed": 20261208 + index},
        })
        samples.append(normalize_label(sampled["response"]))
    counts = Counter(samples)
    agreement = max(counts.values()) / len(samples)
    return {
        "candidate": normalize_label(response["response"]), "generated_text": response["response"],
        "raw_label_probabilities": raw, "normalized_label_probabilities": normalized,
        "label_log_probabilities": log_probs,
        "predictive_entropy": -sum(value * math.log(value) for value in normalized.values()),
        "sampled_answers": samples, "sampled_answer_agreement": agreement,
        "input_tokens": response["prompt_eval_count"], "output_tokens": response["eval_count"],
        "latency_seconds": response["total_duration"] / 1e9,
        "observed_gpu_memory_before_mib": memory_before,
        "observed_gpu_memory_after_mib": gpu_memory_mib(),
    }


def proofwriter_examples(root: Path) -> list[dict]:
    selected = []
    wanted = {(depth, label) for depth in (0, 2, 5) for label in ("true", "false", "unknown")}
    mapping = {True: "true", False: "false", "Unknown": "unknown"}
    for depth in (0, 2, 5):
        path = root / "OWA" / f"depth-{depth}" / "meta-dev.jsonl"
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                item = json.loads(line)
                for question_id, question in item["questions"].items():
                    label = mapping[question["answer"]]
                    key = (depth, label)
                    if key not in wanted:
                        continue
                    result = verify_question(item, question)
                    selected.append({
                        "example_id": f"proofwriter-d{depth}-dev-{line_number}-{question_id}",
                        "source": "ProofWriter-V2020.12.3", "theory_id": item["id"],
                        "evidence": item["theory"], "question": question["question"],
                        "gold": label.title(), "verifier": result.status.value,
                    })
                    wanted.remove(key)
                if not any(pair[0] == depth for pair in wanted):
                    break
    if wanted:
        raise RuntimeError(f"missing ProofWriter strata: {wanted}")
    return selected


def literal_text(literal) -> str:
    return f"{literal.entity} is {'not ' if literal.negated else ''}{literal.predicate}."


def synthetic_examples() -> list[dict]:
    from verification import ForwardChainer

    chosen = {}
    for example in SyntheticGenerator(20261208).generate(100):
        if example.label not in chosen:
            rule_text = " ".join(
                "If " + " and ".join(literal_text(a) for a in rule.antecedents)
                + " then " + literal_text(rule.consequent) for rule in example.rules
            )
            chosen[example.label] = {
                "example_id": example.example_id, "source": "synthetic-v2",
                "theory_id": example.theory_id,
                "evidence": " ".join(literal_text(fact) for fact in example.facts) + " " + rule_text,
                "question": literal_text(example.query), "gold": example.label.title(),
                "verifier": ForwardChainer(example.facts, example.rules).verify(example.query).status.value,
            }
    return [chosen[label] for label in ("true", "false", "unknown", "conflict")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proofwriter-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/phase2_ollama_pilot"))
    parser.add_argument("--agreement-samples", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    examples = proofwriter_examples(args.proofwriter_root) + synthetic_examples()
    inference_path = args.output / "inference.jsonl"
    evaluation_path = args.output / "evaluation_labels.jsonl"
    feature_path = args.output / "monitor_features.jsonl"
    for path in (inference_path, evaluation_path, feature_path):
        path.write_text("", encoding="utf-8")
    evaluation_rows = []
    started = time.time()
    for example in examples:
        prompt = (
            "Answer with exactly one word: True, False, or Unknown.\n"
            f"Evidence: {example['evidence']}\nQuestion: {example['question']}"
        )
        result = infer(prompt, args.agreement_samples)
        inference = {key: value for key, value in example.items() if key not in {"gold"}}
        inference.update(result)
        inference.update(model=MODEL, model_revision=MODEL_BLOB, frozen=True,
                         quantization="Q4_K_M", prompt=prompt)
        evaluation = {"example_id": example["example_id"], "gold": example["gold"]}
        correct = int(result["candidate"] == example["gold"])
        sorted_probs = sorted(result["normalized_label_probabilities"].values(), reverse=True)
        features = {
            "example_id": example["example_id"], "theory_id": example["theory_id"],
            "source": example["source"], "correct": correct,
            "max_confidence": sorted_probs[0], "confidence_margin": sorted_probs[0] - sorted_probs[1],
            "predictive_entropy": result["predictive_entropy"],
            "sample_agreement": result["sampled_answer_agreement"],
            "verifier_supports": int(example["verifier"] == result["candidate"].lower()),
            "verifier_conflicts": int(example["verifier"] == "conflict"),
        }
        with inference_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(inference, sort_keys=True) + "\n")
        with evaluation_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(evaluation, sort_keys=True) + "\n")
        with feature_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(features, sort_keys=True) + "\n")
        evaluation_rows.append((example, result, features))
    gold = [row[0]["gold"] for row in evaluation_rows if row[0]["gold"] != "Conflict"]
    predicted = [row[1]["candidate"] for row in evaluation_rows if row[0]["gold"] != "Conflict"]
    correctness = [row[2]["correct"] for row in evaluation_rows if row[0]["gold"] != "Conflict"]
    confidence = [row[2]["max_confidence"] for row in evaluation_rows if row[0]["gold"] != "Conflict"]
    metrics = classification_metrics(gold, predicted)
    metrics.update(
        brier=float(brier_score_loss(correctness, confidence)),
        ece=expected_calibration_error(correctness, confidence, 5),
    )
    if len(set(correctness)) == 2:
        metrics.update(auroc=float(roc_auc_score(correctness, confidence)),
                       auprc=float(average_precision_score(correctness, confidence)))
    summary = {
        "stage": "preliminary_contingency_pilot", "scientific_significance_claimed": False,
        "model": MODEL, "model_revision": MODEL_BLOB, "frozen": True,
        "quantization": "Q4_K_M", "exact_hf_baseline": False,
        "examples": len(examples), "proofwriter_examples": 9, "synthetic_examples": 4,
        "agreement_samples_per_example": args.agreement_samples,
        "elapsed_seconds": time.time() - started, "metrics_excluding_conflict": metrics,
        "correctness_class_counts": dict(Counter(correctness)),
        "risk_coverage": risk_coverage_curve(correctness, confidence),
        "warning": "Small stratified quantized pilot; no significance or exact-baseline claim.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
