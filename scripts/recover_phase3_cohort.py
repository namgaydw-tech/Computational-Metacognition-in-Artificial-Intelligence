"""Seed an analysis cohort with eligible saved records, retaining the original run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.audit_phase3_candidates import keyed
from scripts.collect_phase3_candidates import load_exclusions, synthetic_selection


def recover(original: Path, destination: Path, exclusions: Path) -> None:
    excluded = load_exclusions(exclusions)
    manifest = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    synthetic_ids = {row["example_id"] for row in synthetic_selection(manifest["seed"], excluded)}
    saved = keyed(original / "inference.jsonl")
    retained = {
        key for key, row in saved.items()
        if row["theory_id"] not in excluded
        and (row["source"] != "synthetic-v2" or key in synthetic_ids)
    }
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("inference.jsonl", "evaluation_labels.jsonl", "monitor_features.jsonl"):
        with (destination / name).open("x", encoding="utf-8") as output:
            for key, row in keyed(original / name).items():
                if key in retained:
                    output.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"reused": len(retained), "removed_ids": sorted(set(saved) - retained)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, default=Path("results/phase3_candidates"))
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, default=Path("results/phase2_ollama_pilot/inference.jsonl"))
    args = parser.parse_args()
    recover(args.original, args.destination, args.exclusions)
