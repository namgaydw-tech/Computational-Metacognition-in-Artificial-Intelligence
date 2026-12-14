"""Streaming ProofWriter JSONL ingestion with provenance checks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProofWriterRecord:
    record_id: str
    theory: str
    question: str
    label: str
    depth: int | None
    source_sha256: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_records(path: str | Path) -> Iterator[ProofWriterRecord]:
    source = Path(path)
    checksum = file_sha256(source)
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            theory = item.get("theory") or item.get("context") or item.get("triples", "")
            questions = item.get("questions")
            if isinstance(questions, dict):
                iterable = questions.values()
            elif isinstance(questions, list):
                iterable = questions
            else:
                iterable = [item]
            for q_index, question in enumerate(iterable):
                text = question.get("question") or question.get("query")
                raw_label = question.get("answer", question.get("label"))
                if text is None or raw_label is None:
                    raise ValueError(f"Missing question/label at line {line_number}")
                label = {True: "true", False: "false", "unknown": "unknown"}.get(
                    raw_label, str(raw_label).lower()
                )
                record_id = str(question.get("id") or f"line-{line_number}-q{q_index}")
                yield ProofWriterRecord(
                    record_id=record_id, theory=str(theory), question=str(text), label=label,
                    depth=question.get("QDep", question.get("depth")), source_sha256=checksum,
                )

