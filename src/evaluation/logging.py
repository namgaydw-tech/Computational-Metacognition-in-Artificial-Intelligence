"""Append-only JSONL logging with gold labels kept out of inference records."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class InferenceRecord:
    run_id: str
    example_id: str
    model_revision: str
    candidate: str
    probabilities: dict[str, float]
    entropy: float
    token_count: int
    latency_seconds: float
    peak_memory_bytes: int


def append_inference(path: str | Path, record: InferenceRecord) -> None:
    payload = asdict(record)
    forbidden = {"gold", "gold_label", "ground_truth", "proof"}
    if forbidden.intersection(payload):
        raise ValueError("inference records may not contain evaluation-only fields")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
