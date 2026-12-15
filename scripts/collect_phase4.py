"""Collect new theories without selecting on verifier outcomes."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from data.proofwriter_logic import verify_question
from data.synthetic import SyntheticGenerator
from scripts.audit_phase3_candidates import keyed
from scripts.collect_phase3_candidates import LABEL_MAP, append
from scripts.prepare_proofwriter_manifests import train_partition
from scripts.run_ollama_real_pilot import MODEL_BLOB, infer, literal_text

SEED = 20261215
ROOT = Path("data/raw/proofwriter/proofwriter-dataset-V2020.12.3")
OUT = Path("results/runs/phase4_cohort")
PRIOR = (
    Path("results/phase2_ollama_pilot/inference.jsonl"),
    Path("results/runs/phase3_exclusion_corrected/inference.jsonl"),
)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def sample(root, prior, quota):
    seen = {row["theory_id"] for row in prior}
    contexts = {" ".join(row["evidence"].lower().split()) for row in prior}
    counts = Counter()
    rows = []
    for official in ("train", "dev"):
        allowed = ("train", "calibration") if official == "train" else ("development",)
        for depth in (0, 1, 2, 3, 5):
            goals = {(split, depth, label) for split in allowed for label in LABEL_MAP.values()}
            path = root / "OWA" / f"depth-{depth}" / f"meta-{official}.jsonl"
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    item = json.loads(line)
                    context = " ".join(item["theory"].lower().split())
                    if item["id"] in seen or context in contexts:
                        continue
                    split = train_partition(sha(context), SEED) if official == "train" else "development"
                    for key, question in item["questions"].items():
                        gold = LABEL_MAP[question["answer"]]
                        cell = split, depth, gold
                        if counts[cell] >= quota:
                            continue
                        rows.append(({
                            "example_id": f"p4-{depth}-{item['id']}-{key}", "theory_id": item["id"],
                            "source": "ProofWriter-V2020.12.3", "split": split, "depth_folder": depth,
                            "sample_locator": f"depth-{depth}/meta-{official}.jsonl:{number}:{key}",
                            "evidence": item["theory"], "question": question["question"],
                        }, gold.title(), item, question))
                        counts[cell] += 1
                        seen.add(item["id"])
                        contexts.add(context)
                        break
                    if all(counts[cell] >= quota for cell in goals):
                        break
            if not all(counts[cell] == quota for cell in goals):
                raise ValueError(f"Incomplete ProofWriter strata at {depth}/{official}")
    generator = SyntheticGenerator(SEED)
    goals = {(split, label) for split in ("train", "calibration", "development")
             for label in LABEL_MAP.values()}
    for index in range(1000, 1500):
        for example in generator.generate_theory(index):
            cell = example.split, example.label
            if cell not in goals or counts[cell] >= quota or example.theory_id in seen:
                continue
            rules = [
                "If " + " and ".join(literal_text(atom) for atom in rule.antecedents)
                + " then " + literal_text(rule.consequent) for rule in example.rules
            ]
            evidence = " ".join([*(literal_text(fact) for fact in example.facts), *rules])
            rows.append(({
                "example_id": f"p4-synthetic-{example.example_id}", "theory_id": example.theory_id,
                "source": "synthetic-v2", "split": example.split, "evidence": evidence,
                "question": literal_text(example.query),
            }, example.label.title(), None, example))
            counts[cell] += 1
            seen.add(example.theory_id)
            break
        if all(counts[cell] == quota for cell in goals):
            break
    if not all(counts[cell] == quota for cell in goals):
        raise ValueError("Incomplete synthetic strata")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-cell", type=int, default=2)
    args = parser.parse_args()
    prior = [row for path in PRIOR for row in keyed(path).values()]
    cases = sample(ROOT, prior, args.per_cell)
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "inference.jsonl"
    targets = args.out / "labels.jsonl"
    manifest = {"run_id": "phase4-q4km-cohort", "model_revision": MODEL_BLOB,
                "selection_seed": SEED, "sampling_seed": 20261208, "per_cell": args.per_cell,
                "selected": len(cases), "selection_sha256": sha(" ".join(case[0]["example_id"] for case in cases)),
                "filter_on_verifier": False, "final_test_opened": False}
    contract = args.out / "manifest.json"
    if contract.is_file() and json.loads(contract.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Resume configuration differs")
    contract.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    existing = keyed(results) if results.exists() else {}
    existing_labels = keyed(targets) if targets.exists() else {}
    for case, gold, item, question in cases:
        sample_id = case["example_id"]
        if sample_id not in existing_labels:
            append(targets, {"example_id": sample_id, "gold": gold})
        if sample_id in existing:
            continue
        prompt = ("Answer with exactly one word: True, False, or Unknown.\n"
                  f"Evidence: {case['evidence']}\nQuestion: {case['question']}")
        try:
            from verification import ForwardChainer

            verdict = (verify_question(item, question).status.value if item else
                       ForwardChainer(question.facts, question.rules).verify(question.query).status.value).title()
        except (ValueError, KeyError, TypeError) as error:
            verdict = "Unavailable"
            append(args.out / "verifier_errors.jsonl", {"example_id": sample_id, "error": str(error)})
        started = time.perf_counter()
        try:
            result = infer(prompt, 2)
        except (ValueError, RuntimeError, OSError, KeyError) as error:
            append(args.out / "inference_errors.jsonl", {"example_id": sample_id, "error": str(error)})
            continue
        append(results, {**case, **result, "verifier": verdict, "revision": MODEL_BLOB,
                         "prompt_sha256": sha(prompt),
                         "all_calls_wall_seconds": time.perf_counter() - started})
        print(sample_id, result["candidate"], flush=True)


if __name__ == "__main__":
    main()
