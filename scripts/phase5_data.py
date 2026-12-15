"""Audit exact-source candidates and prepare strictly separated adapter objectives."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from scripts.phase5_exact import DATA, REVISION, SEED, read, write
from scripts.train_qlora import file_hash


def review_prompt(row):
    return (f"Evidence: {row['evidence']}\nClaim: {row['question']}\n"
            f"Candidate: {row['candidate']}\n"
            "Judge the candidate under open-world rules. Start with Correct or Incorrect; "
            "then give Sufficient or Insufficient evidence for either side; then the correct label.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint", action="store_true", help="After independent adapter evaluation")
    args = parser.parse_args()
    if args.joint:
        for split in ("train", "development"):
            reasoning = read(DATA / f"FT01-V2_{split}.jsonl")
            review = read(DATA / f"FT02-V2_{split}.jsonl")
            rng = random.Random(SEED)
            rng.shuffle(reasoning)
            rng.shuffle(review)
            rows = [row for pair in zip(reasoning, review) for row in pair]
            write(DATA / f"FT03_{split}.jsonl", rows)
        return
    candidates = read(DATA / "candidates.jsonl")
    inputs = read(DATA / "inputs_inference.jsonl")
    targets = {row["example_id"]: row["gold"] for row in read(DATA / "gold.jsonl")}
    verdicts = {row["example_id"]: row["verifier"] for row in read(DATA / "verified_evidence.jsonl")}
    if len(candidates) != len(inputs) or {row["example_id"] for row in candidates} != set(targets) or set(
        verdicts
    ) != set(targets):
        raise ValueError("Incomplete candidate collection")
    if len({row["theory_id"] for row in candidates}) != len(candidates):
        raise ValueError("Repeated theory")
    if len({" ".join(row["evidence"].lower().split()) for row in candidates}) != len(candidates):
        raise ValueError("Repeated normalized theory")
    for case, row in zip(inputs, candidates):
        if (any(row[key] != value for key, value in case.items()) or row["revision"] != REVISION
                or row["split"] == "test" or {"gold", "correct", "proof"} & row.keys()
                or abs(sum(row["normalized_label_probabilities"].values()) - 1) > 1e-6):
            raise ValueError(f"Invalid packet {row['example_id']}")
    rng = random.Random(SEED)
    outputs = {}
    for name in ("FT01-V2", "FT02-V2"):
        for split in ("train", "development"):
            records = []
            for row in candidates:
                if row["split"] != split:
                    continue
                gold = targets[row["example_id"]]
                correct = row["candidate"] == gold
                marker = "Correct" if correct else "Incorrect"
                support = "Insufficient" if gold == "Unknown" else "Sufficient"
                prompt, label = ((row["prompt"], gold) if name == "FT01-V2" else
                                 (review_prompt(row), f"{marker}; {support}; {gold}"))
                records.append({"prompt": prompt, "label": label})
            if name == "FT01-V2" and split == "train":
                records.extend(read(Path("data/processed/phase4_qlora/FT01_train.jsonl")))
            if name == "FT02-V2" and split == "train":
                good = [row for row in records if row["label"].startswith("Correct")]
                bad = [row for row in records if row["label"].startswith("Incorrect")]
                for group in (good, bad):
                    records.extend(rng.choices(group, k=max(len(good), len(bad)) - len(group)))
            rng.shuffle(records)
            path = DATA / f"{name}_{split}.jsonl"
            write(path, records)
            outputs[path.name] = {"n": len(records), "labels": dict(Counter(row["label"] for row in records)),
                                  "sha256": file_hash(path)}
    hard = [row for row in candidates if row["split"] == "train" and row["candidate"] != targets[row["example_id"]]
            and row["normalized_label_probabilities"][row["candidate"]] >= 0.8]
    result = {"run_id": "phase5-data-audit", "revision": REVISION, "seed": SEED,
              "cases": len(candidates), "splits": dict(Counter(row["split"] for row in candidates)),
              "sources": dict(Counter(row["source"] for row in candidates)), "test_opened": False,
              "inference_packet_sha256": file_hash(DATA / "inputs_inference.jsonl"),
              "gold_sha256": file_hash(DATA / "gold.jsonl"),
              "evidence_verification_sha256": file_hash(DATA / "verified_evidence.jsonl"),
              "verifier_disagreements": sum(verdicts[key] != article for key, article in targets.items()),
              "confident_errors_train": len(hard), "outputs": outputs}
    (DATA / "training_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
