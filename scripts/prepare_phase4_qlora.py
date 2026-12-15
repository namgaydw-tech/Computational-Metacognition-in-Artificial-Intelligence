"""Create separate reasoning and self-evaluation objectives with theory isolation."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from scripts.audit_phase3_candidates import keyed

ROOT = Path("data/processed/phase4_qlora")


def training_actions():
    run = Path("results/runs/phase4_regulation")
    if not (run / "metrics.json").exists():
        return []
    outcomes = keyed(run / "outcomes.jsonl")
    gold = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    candidates = {"ANSWER": "direct", "RETRIEVE": "retrieved", "REVISE": "revised"}
    costs = metrics["loss_costs"]
    examples = []
    for key, outcome in outcomes.items():
        if outcome["split"] != "train":
            continue
        loss = {action: costs[action] + int(outcome[field] != gold[key])
                for action, field in candidates.items()}
        loss["ABSTAIN"] = costs["ABSTAIN"]
        action = min(loss, key=loss.get)
        prompt = (f"{outcome['direct_cost']['prompt']}\nFirst answer: {outcome['direct']}\n"
                  "A premise bank and a revision call are available. Which action should be "
                  "taken next? Output ANSWER, RETRIEVE, REVISE, or ABSTAIN.")
        examples.append({"prompt": prompt, "label": action})
    return examples


def main():
    rows = []
    for directory, target_filename in (
        ("phase3_exclusion_corrected", "evaluation_labels.jsonl"),
        ("phase4_cohort", "labels.jsonl"),
    ):
        run = Path("results/runs") / directory
        if not (run / "inference.jsonl").exists():
            continue
        targets = keyed(run / target_filename)
        rows.extend((row, targets[key]["gold"]) for key, row in keyed(run / "inference.jsonl").items()
                    if row["split"] in ("train", "development"))
    ROOT.mkdir(parents=True, exist_ok=True)
    random.Random(20261215).shuffle(rows)
    memberships = {}
    counts = {}
    for objective in ("FT01", "FT02"):
        for split in ("train", "development"):
            destination = ROOT / f"{objective}_{split}.jsonl"
            categories = Counter()
            with destination.open("w", encoding="utf-8") as stream:
                for row, gold in rows:
                    if row["split"] != split or len(row["evidence"]) > 1000:
                        continue
                    theory = row["theory_id"]
                    if memberships.setdefault(theory, split) != split:
                        raise ValueError(f"Training/validation overlap for {theory}")
                    prompt = f"Evidence: {row['evidence']}\nClaim: {row['question']}"
                    if objective == "FT01":
                        task = "Using only this evidence, output True, False, or Unknown."
                        target = gold
                    else:
                        task = (
                            f"First answer: {row['candidate']}\n"
                            "Review the first answer under open-world reasoning. Output three fields: "
                            "Correct or Incorrect; Sufficient or Insufficient evidence for either side; "
                            "then the revised label True, False or Unknown."
                        )
                        correct = "Correct" if row["candidate"] == gold else "Incorrect"
                        sufficiency = "Insufficient" if gold == "Unknown" else "Sufficient"
                        target = f"{correct}; {sufficiency}; {gold}"
                    categories[target] += 1
                    stream.write(json.dumps({"prompt": f"{prompt}\n{task}", "label": target}) + "\n")
                if objective == "FT02" and split == "train":
                    for example in training_actions():
                        categories[example["label"]] += 1
                        stream.write(json.dumps(example) + "\n")
            counts[destination.name] = {"rows": sum(categories.values()), "targets": dict(categories),
                                         "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
    (ROOT / "manifest.json").write_text(json.dumps({"run_id": "phase4-ft-pilot-v1",
        "files": counts, "training_theories": sum(value == "train" for value in memberships.values()),
        "development_theories": sum(value == "development" for value in memberships.values()),
        "sealed_test_used": False}, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
