"""Export separately labeled FT01 and FT02 development pilot datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.audit_phase3_candidates import keyed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/phase3_qlora"))
    args = parser.parse_args()
    candidates = keyed(args.run / "inference.jsonl")
    targets = keyed(args.run / "evaluation_labels.jsonl")
    args.output.mkdir(parents=True, exist_ok=True)
    for objective in ("FT01", "FT02"):
        for split in ("train", "development"):
            with (args.output / f"{objective}_{split}.jsonl").open("w", encoding="utf-8") as handle:
                for sample_id, row in candidates.items():
                    if row["split"] != split or len(row["evidence"]) > 1200:
                        continue
                    prompt = f"Evidence: {row['evidence']}\nQuestion: {row['question']}"
                    gold = targets[sample_id]["gold"]
                    if objective == "FT01":
                        suffix = "Return True, False, or Unknown using only the supplied evidence."
                        label = gold
                    else:
                        suffix = (f"Candidate: {row['candidate']}\n"
                                  "Judge whether the candidate follows the open-world decision rule. "
                                  "Return Correct or Incorrect.")
                        label = "Correct" if row["candidate"] == gold else "Incorrect"
                    handle.write(json.dumps({"prompt": f"{prompt}\n{suffix}", "label": label}) + "\n")


if __name__ == "__main__":
    main()
