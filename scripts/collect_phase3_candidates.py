"""Resumable, theory-disjoint candidate collection from the frozen Ollama contingency model."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from collections import Counter
from pathlib import Path

from data.proofwriter_logic import verify_question
from data.synthetic import SyntheticGenerator
from scripts.prepare_proofwriter_manifests import train_partition
from scripts.run_ollama_real_pilot import MODEL, MODEL_BLOB, infer, literal_text
from verification import ForwardChainer

LABEL_MAP = {True: "true", False: "false", "Unknown": "unknown"}
QUOTAS = {"train": 8, "calibration": 3, "development": 2}


def load_exclusions(path: Path | None) -> set[str]:
    if path is None or not path.exists():
        return set()
    return {json.loads(line)["theory_id"] for line in path.read_text(encoding="utf-8").splitlines()}


def proofwriter_selection(root: Path, excluded: set[str], seed: int) -> list[dict]:
    selected = []
    counts = Counter()
    for official in ("train", "dev"):
        for depth in (0, 1, 2, 3, 5):
            path = root / "OWA" / f"depth-{depth}" / f"meta-{official}.jsonl"
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    item = json.loads(line)
                    if item["id"] in excluded:
                        continue
                    theory_digest = hashlib.sha256(item["theory"].lower().encode()).hexdigest()
                    split = (train_partition(theory_digest, seed) if official == "train"
                             else "development")
                    for question_id, question in item["questions"].items():
                        label = LABEL_MAP[question["answer"]]
                        key = (split, depth, label)
                        if counts[key] >= QUOTAS[split]:
                            continue
                        verifier = verify_question(item, question).status.value
                        if verifier != label:
                            raise RuntimeError(f"verifier disagreement for {item['id']}:{question_id}")
                        selected.append({
                            "example_id": f"pw-{split}-d{depth}-{item['id']}-{question_id}",
                            "theory_id": item["id"], "split": split,
                            "source": "ProofWriter-V2020.12.3", "depth": depth,
                            "evidence": item["theory"], "question": question["question"],
                            "gold": label.title(), "verifier": verifier,
                            "explicit_negation": " not " in f" {question['question'].lower()} ",
                            "evidence_complete": label != "unknown",
                        })
                        counts[key] += 1
                    required_splits = ("train", "calibration") if official == "train" else ("development",)
                    if all(counts[(required_split, depth, label)] >= QUOTAS[required_split]
                           for required_split in required_splits
                           for label in ("true", "false", "unknown")):
                        break
    missing = {
        (split, depth, label): QUOTAS[split] - counts[(split, depth, label)]
        for split in QUOTAS for depth in (0, 1, 2, 3, 5)
        for label in ("true", "false", "unknown")
        if counts[(split, depth, label)] < QUOTAS[split]
    }
    if missing:
        raise RuntimeError(f"unfilled strata: {missing}")
    return selected


def synthetic_selection(seed: int, excluded: set[str] | None = None) -> list[dict]:
    selected = []
    counts = Counter()
    for example in SyntheticGenerator(seed).generate(500):
        if (example.split not in QUOTAS or example.label == "conflict"
                or example.theory_id in (excluded or ())):
            continue
        key = (example.split, example.label)
        if counts[key] >= 2:
            continue
        rule_text = " ".join(
            "If " + " and ".join(literal_text(a) for a in rule.antecedents)
            + " then " + literal_text(rule.consequent) for rule in example.rules
        )
        selected.append({
            "example_id": f"syn-{example.split}-{example.example_id}",
            "theory_id": example.theory_id, "split": example.split, "source": "synthetic-v2",
            "depth": len(example.proof),
            "evidence": " ".join(literal_text(fact) for fact in example.facts) + " " + rule_text,
            "question": literal_text(example.query), "gold": example.label.title(),
            "verifier": ForwardChainer(example.facts, example.rules).verify(example.query).status.value,
            "explicit_negation": example.query.negated or any(fact.negated for fact in example.facts),
            "evidence_complete": example.label != "unknown",
        })
        counts[key] += 1
        if all(counts[(split, label)] >= 2 for split in QUOTAS
               for label in ("true", "false", "unknown")):
            break
    return selected


def append(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proofwriter-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/phase3_candidates"))
    parser.add_argument("--exclude-inference", type=Path)
    parser.add_argument("--agreement-samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--exclude-synthetic", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    inference_path = args.output / "inference.jsonl"
    labels_path = args.output / "evaluation_labels.jsonl"
    features_path = args.output / "monitor_features.jsonl"
    failures_path = args.output / "failures.jsonl"
    existing = set()
    if inference_path.exists():
        existing = {json.loads(line)["example_id"] for line in inference_path.read_text().splitlines()}
    exclusions = load_exclusions(args.exclude_inference)
    examples = proofwriter_selection(
        args.proofwriter_root, exclusions, args.seed
    ) + synthetic_selection(args.seed, exclusions if args.exclude_synthetic else None)
    manifest = {
        "stage": "phase3_candidate_collection", "model": MODEL, "model_revision": MODEL_BLOB,
        "quantization": "Q4_K_M", "exact_hf_baseline": False, "seed": args.seed,
        "agreement_samples": args.agreement_samples, "planned_examples": len(examples),
        "split_counts": dict(Counter(example["split"] for example in examples)),
        "config_sha256": hashlib.sha256(json.dumps({
            "model": MODEL_BLOB, "seed": args.seed, "agreement": args.agreement_samples,
            "quotas": QUOTAS,
        }, sort_keys=True).encode()).hexdigest(),
    }
    if args.exclude_synthetic:
        manifest["exclude_synthetic"] = True
        manifest["selected_ids_sha256"] = hashlib.sha256(
            "\n".join(sorted(example["example_id"] for example in examples)).encode()
        ).hexdigest()
    if not existing.issubset({example["example_id"] for example in examples}):
        raise ValueError("Checkpoint contains samples outside the selected cohort")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    started = time.time()
    for index, example in enumerate(examples, 1):
        if example["example_id"] in existing:
            continue
        prompt = (
            "Answer with exactly one word: True, False, or Unknown.\n"
            f"Evidence: {example['evidence']}\nQuestion: {example['question']}"
        )
        try:
            result = infer(prompt, args.agreement_samples)
            candidate = result["candidate"]
            probabilities = result["normalized_label_probabilities"]
            ordered = sorted(probabilities.values(), reverse=True)
            inference = {key: value for key, value in example.items() if key != "gold"}
            inference.update(result)
            inference.update(model=MODEL, model_revision=MODEL_BLOB, frozen=True,
                             quantization="Q4_K_M", prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            evaluation = {"example_id": example["example_id"], "theory_id": example["theory_id"],
                          "split": example["split"], "gold": example["gold"]}
            feature = {
                "example_id": example["example_id"], "theory_id": example["theory_id"],
                "split": example["split"], "source": example["source"],
                "correct": int(candidate == example["gold"]), "max_confidence": ordered[0],
                "confidence_margin": ordered[0] - ordered[1],
                "predictive_entropy": result["predictive_entropy"],
                "sample_agreement": result["sampled_answer_agreement"],
                "evidence_available": int(bool(example["evidence"])),
                "evidence_complete": int(example["evidence_complete"]),
                "explicit_negation": int(example["explicit_negation"]),
                "verifier_supports": int(example["verifier"] == candidate.lower()),
                "verifier_conflicts": int(example["verifier"] == "conflict"),
                "depth": example["depth"],
            }
            append(inference_path, inference)
            append(labels_path, evaluation)
            append(features_path, feature)
            existing.add(example["example_id"])
            print(json.dumps({"completed": index, "total": len(examples),
                              "example_id": example["example_id"], "candidate": candidate}))
        except Exception as error:  # noqa: BLE001 - every failed sample must be recoverable
            append(failures_path, {"example_id": example["example_id"], "error": repr(error),
                                   "traceback": traceback.format_exc()})
    manifest.update(completed=len(existing), elapsed_seconds=time.time() - started,
                    failures=sum(1 for _ in failures_path.open()) if failures_path.exists() else 0)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
