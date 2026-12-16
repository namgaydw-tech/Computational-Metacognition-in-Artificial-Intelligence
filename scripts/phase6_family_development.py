"""Validate the supplement on the already-exposed authored trajectories."""
import json
from collections import Counter
from pathlib import Path

from scripts.phase5_exact import read
from scripts.phase6_closeout import protocol_hash
from scripts.phase6_family import skeleton
from scripts.phase6_structure_development import build
from scripts.phase6_trajectories import make_cases
from scripts.train_qlora import file_hash


def main():
    authored = make_cases(include_visible_logic=True)
    parents = {r["template_id"]: r["visible_logic"] for r in authored if r["mode"] == 0}
    fixtures = [
        ("train", [r for r in authored if r["split"] == "train"]),
        ("development", [r for r in authored if r["split"] == "development"]),
        ("rehearsal", read(Path("results/runs/phase6_closeout/inputs.jsonl"))),
    ]
    summary = {}
    keys = {}
    for name, rows in fixtures:
        seen = Counter()
        lineage_keys = {}
        for row in rows:
            if row["split"] not in {"train", "development"}:
                raise ValueError("Unexposed source")
            parent = row.get("template_id")
            if parent is None:
                parent = next(r["template_id"] for r in authored if r["example_id"] == row["example_id"])
            _, rules, query = build(parents[parent])
            encoded = skeleton(rules, query, parent_verified=True)
            if lineage_keys.setdefault(parent, encoded) != encoded:
                raise ValueError("A parent changed under evidence manipulation")
            seen[encoded] += 1
        keys[name] = set(seen)
        summary[name] = {"cases": len(rows), "authored_template_ids": len(lineage_keys),
                         "conservative_skeletons": len(seen)}
    path = Path("results/phase6/family_supplement_validation.json")
    artifact = {"stage": "excluded development-only fixtures",
                "v1_protocol_sha256": protocol_hash(), "test_opened": False,
                "sources": summary, "train_development_skeleton_overlap": len(keys["train"] & keys["development"]),
                "development_rehearsal_skeleton_overlap": len(keys["development"] & keys["rehearsal"]),
                "algorithm_sha256": file_hash(Path("scripts/phase6_family.py")),
                "baseline_prototype_report_sha256": file_hash(Path("results/phase6/structural_prototype.json"))}
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
