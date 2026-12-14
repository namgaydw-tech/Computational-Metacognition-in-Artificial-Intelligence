"""Audit the official ProofWriter OWA release without loading it into memory."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def digest(text: str) -> str:
    return hashlib.sha256(normalized(text).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/data_audit/proofwriter.json"))
    args = parser.parse_args()
    primary_depths = {"depth-0", "depth-1", "depth-2", "depth-3", "depth-5"}
    primary_files = {"meta-train.jsonl", "meta-dev.jsonl", "meta-test.jsonl"}
    files = sorted(
        path for path in (args.root / "OWA").glob("depth-*/meta-*.jsonl")
        if path.parent.name in primary_depths and path.name in primary_files
    )
    if not files:
        raise FileNotFoundError(f"No OWA meta JSONL files under {args.root}")
    totals = Counter()
    labels = Counter()
    depths = Counter()
    split_theories: dict[str, set[str]] = defaultdict(set)
    sample_hashes = Counter()
    negation_questions = 0
    file_records = []
    for path in files:
        split = path.stem.removeprefix("meta-")
        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        line_count = question_count = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                line_count += 1
                theory_text = str(item.get("theory") or item.get("context") or item.get("triples", ""))
                theory_key = digest(theory_text or str(item.get("id", line_count)))
                split_theories[split].add(theory_key)
                questions = item.get("questions", {})
                iterable = questions.values() if isinstance(questions, dict) else questions
                for question in iterable:
                    question_count += 1
                    text = str(question.get("question") or question.get("query", ""))
                    raw = question.get("answer", question.get("label"))
                    label = {True: "true", False: "false", None: "unknown"}.get(raw, str(raw).lower())
                    labels[label] += 1
                    depth = question.get("QDep", question.get("depth", "missing"))
                    depths[str(depth)] += 1
                    sample_hashes[digest(theory_text + "\n" + text)] += 1
                    negation_questions += int(" not " in f" {text.lower()} ")
        totals["theories"] += line_count
        totals["questions"] += question_count
        file_records.append({"path": str(path), "sha256": file_hash, "theories": line_count,
                             "questions": question_count})
    split_names = sorted(split_theories)
    overlap = {
        f"{left}:{right}": len(split_theories[left] & split_theories[right])
        for index, left in enumerate(split_names) for right in split_names[index + 1:]
    }
    payload = {
        "dataset": "ProofWriter", "version": "V2020.12.3", "world": "OWA",
        "source": "https://aristo-data-public.s3-us-west-2.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip",
        "license_note": "Release has no embedded LICENSE; provenance traces to Apache-2.0 RuleTaker. Verify before redistribution.",
        "files": file_records, "totals": dict(totals), "label_distribution": dict(labels),
        "reasoning_depth_distribution": dict(depths), "theory_overlap": overlap,
        "exact_duplicate_samples": sum(count - 1 for count in sample_hashes.values() if count > 1),
        "questions_with_explicit_not": negation_questions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
