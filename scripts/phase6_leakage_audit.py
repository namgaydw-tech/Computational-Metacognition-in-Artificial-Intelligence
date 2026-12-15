"""Recompute historical symbolic fields directly from rendered evidence, never from targets."""
import json
import re
from collections import Counter
from pathlib import Path

from scripts.phase5_exact import DATA, read, write
from scripts.train_qlora import file_hash
from verification import ForwardChainer, Literal, Rule

OUT = Path("results/phase6")
AUDITED = Path("data/processed/phase6_audit")
SYNTHETIC_ATOM = re.compile(r"(\w+) is (not )?(\w+)\.")


def atom(text):
    match = SYNTHETIC_ATOM.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"Unsupported synthetic literal: {text}")
    entity, negative, predicate = match.groups()
    return Literal(predicate, entity, bool(negative))


def verify_visible(evidence, question):
    facts, *rules = re.split(r"\bIf ", evidence)
    facts = [atom(part + ".") for part in facts.split(".") if part.strip()]
    parsed = []
    for rule in rules:
        conditions, output = rule.split(" then ")
        parsed.append(Rule(tuple(atom(value) for value in conditions.split(" and ")), atom(output)))
    return ForwardChainer(facts, parsed).verify(atom(question)).status.value


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    AUDITED.mkdir(parents=True, exist_ok=True)
    paths = {"phase2": Path("results/phase2_ollama_pilot/inference.jsonl"),
             "phase3_original": Path("results/phase3_candidates/inference.jsonl"),
             "phase3": Path("results/runs/phase3_exclusion_corrected/inference.jsonl"),
             "phase4": Path("results/runs/phase4_cohort/inference.jsonl"),
             "phase5": DATA / "candidates.jsonl"}
    phase5_external = {row["example_id"]: row["verifier"] for row in read(DATA / "verified_evidence.jsonl")}
    external = {}
    checked_fields = {
        "phase3": Path("data/processed/phase3_audited/monitor_features.jsonl"),
        "phase4": DATA / "phase4_reproduced_features.jsonl",
    }
    for phase, path in paths.items():
        rows = read(path)
        if any(row.get("split") == "test" for row in rows):
            raise ValueError("A confirmatory record entered the historical audit")
        evidence_only, verdict_counts = [], Counter()
        changed = 0
        for row in rows:
            if row["source"] != "synthetic-v2":
                continue
            verdict = verify_visible(row["evidence"], row["question"])
            verdict_counts[verdict] += 1
            changed += verdict != row["verifier"].lower()
            if phase == "phase5" and verdict != phase5_external[row["example_id"]].lower():
                raise ValueError("Recomputed monitor feature disagrees with independent audit")
            evidence_only.append({"example_id": row["example_id"], "verdict": verdict})
        target = AUDITED / f"{phase}_evidence_verification.jsonl"
        write(target, evidence_only)
        external[phase] = {"total_records": len(rows), "synthetic_records": len(evidence_only),
                           "recomputed_verdict_counts": dict(verdict_counts),
                           "numerical_changes": changed, "legacy_sha256": file_hash(path),
                           "independent_verdicts_sha256": file_hash(target)}
        if phase in checked_fields:
            replacement = {row["example_id"]: row["verdict"] for row in evidence_only}
            original = read(checked_fields[phase])
            original_by_id = {row["example_id"]: row for row in rows}
            clean = []
            for row in original:
                sample = row["example_id"]
                if sample in replacement:
                    observed = original_by_id[sample]["candidate"].lower()
                    clean.append(dict(row, verifier_supports=int(replacement[sample] == observed),
                                      verifier_conflicts=int(replacement[sample] == "conflict")))
                else:
                    clean.append(row)
            feature_path = AUDITED / f"{phase}_monitor_features.jsonl"
            write(feature_path, clean)
            external[phase]["clean_features_sha256"] = file_hash(feature_path)
            external[phase]["same_feature_records_as_historical_audit"] = clean == original
    cases = read(DATA / "inputs_inference.jsonl")
    legacy = read(DATA / "inputs.jsonl")
    if cases != [{key: value for key, value in row.items() if key != "verifier"} for row in legacy]:
        raise ValueError("Phase V first-order input prompts changed")
    candidates = {row["example_id"]: row for row in read(DATA / "candidates.jsonl")}
    answers = AUDITED / "phase5_frozen_answers.jsonl"
    write(answers, [{k: r[k] for k in ("example_id", "split", "candidate", "normalized_label_probabilities")}
                    for r in candidates.values()])
    features = read(DATA / "monitor_features.jsonl")
    if len(features) != len(cases) or any(
        row["verifier_supports"] != (candidates[row["example_id"]]["candidate"]
                                      == phase5_external[row["example_id"]])
        or row["verifier_conflicts"] != (phase5_external[row["example_id"]] == "Conflict") for row in features
    ):
        raise ValueError("Active Phase V monitor cache fails evidence-feature check")
    (OUT / "leakage_audit.json").write_text(json.dumps({
        "run_id": "phase6-historical-synthetic-verifier-audit", "test_opened": False, "cohorts": external,
        "phase5_unchanged_prompt_count": len(cases), "phase5_audited_monitor_records": len(features),
        "phase5_monitor_features_sha256": file_hash(DATA / "monitor_features.jsonl"),
        "phase5_frozen_answers_sha256": file_hash(answers),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
