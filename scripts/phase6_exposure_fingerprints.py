"""Recover visible-evidence hashes for the archived Phase V generated replay."""
from hashlib import sha256
from pathlib import Path

from retrieval import BM25Index, EvidenceDocument
from scripts.phase5_exact import read
from scripts.phase5_trajectories import case
from scripts.phase6_closeout import save
from scripts.train_qlora import file_hash

SOURCE = Path("results/runs/phase5_trajectories_v2/outcomes.jsonl")
OUTPUT = Path("data/processed/phase6_audit/ravel_exposure.json")


def main():
    rows = read(SOURCE)
    authored = [case(i) for i in range(72)]
    bank = BM25Index([EvidenceDocument(f"p5-{name}", doc, "controlled corpus", "phase5")
                      for name, _, _, _, _, doc in authored if doc])
    if len(rows) != len(authored) or any(
        row["example_id"] != f"phase5-ravel-{i}" or row["corpus_hash"] != bank.corpus_sha256
        or row["split"] not in {"train", "development"} for i, row in enumerate(rows)
    ):
        raise ValueError("Archived replay is inconsistent with the visible-evidence generator")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save(OUTPUT, {"replay_sha256": file_hash(SOURCE),
                  "hashes": [sha256(row[1].strip().lower().encode()).hexdigest() for row in authored]})


if __name__ == "__main__":
    main()
