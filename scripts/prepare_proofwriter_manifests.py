"""Create theory-disjoint locator manifests; raw labels remain in separate evaluation files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def theory_hash(item: dict) -> str:
    theory = str(item.get("theory") or item.get("context") or item.get("triples", item.get("id", "")))
    return hashlib.sha256(theory.strip().lower().encode()).hexdigest()


def train_partition(identifier: str, seed: int) -> str:
    value = int(hashlib.sha256(f"{seed}:{identifier}".encode()).hexdigest()[:16], 16) / 16**16
    return "calibration" if value < 0.2 else "train"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/proofwriter_manifests"))
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    primary_depths = {"depth-0", "depth-1", "depth-2", "depth-3", "depth-5"}
    primary_files = {"meta-train.jsonl", "meta-dev.jsonl", "meta-test.jsonl"}
    paths = sorted(
        path for path in (args.root / "OWA").glob("depth-*/meta-*.jsonl")
        if path.parent.name in primary_depths and path.name in primary_files
    )
    if not paths:
        raise FileNotFoundError("No official OWA meta files found")
    args.output.mkdir(parents=True, exist_ok=True)
    handles = {
        split: (args.output / f"{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "calibration", "development", "test")
    }
    label_handles = {
        split: (args.output / f"{split}_evaluation_labels.jsonl").open("w", encoding="utf-8")
        for split in handles
    }
    seen: dict[str, str] = {}
    try:
        for path in paths:
            official = path.stem.removeprefix("meta-")
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    key = theory_hash(item)
                    split = (train_partition(key, args.seed) if official == "train"
                             else "development" if official == "dev" else "test")
                    if key in seen and seen[key] != split:
                        raise RuntimeError(f"theory leakage between {seen[key]} and {split}: {key}")
                    seen[key] = split
                    questions = item.get("questions", {})
                    iterable = questions.items() if isinstance(questions, dict) else enumerate(questions)
                    for qid, question in iterable:
                        example_id = f"{path.parent.name}:{path.stem}:{line_number}:{qid}"
                        inference = {
                            "example_id": example_id, "theory_hash": key, "source_file": str(path),
                            "source_line": line_number, "question_id": str(qid),
                            "depth_partition": path.parent.name,
                        }
                        evaluation = {
                            "example_id": example_id,
                            "label": question.get("answer", question.get("label")),
                            "proof": question.get("proofsWithIntermediates", question.get("proof")),
                        }
                        handles[split].write(json.dumps(inference, sort_keys=True) + "\n")
                        label_handles[split].write(json.dumps(evaluation, sort_keys=True) + "\n")
    finally:
        for handle in (*handles.values(), *label_handles.values()):
            handle.close()
    print(json.dumps({"theories": len(seen), "seed": args.seed,
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
