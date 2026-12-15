"""Controlled one-action reasoning trials with realized, logged Qwen outcomes."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from retrieval import BM25Index, EvidenceDocument
from scripts.audit_phase3_candidates import keyed
from scripts.collect_phase3_candidates import append
from scripts.run_ollama_real_pilot import MODEL_BLOB
from scripts.run_phase3_regulation import reason
from scripts.train_phase3_controller import ControlledState, masked_predictions, threshold_action
from verification import ForwardChainer, Literal, Rule

ACTIONS = ("ANSWER", "RETRIEVE", "REVISE", "ABSTAIN")
SEED = 20261215


def inputs(index):
    entity = f"Neril{index}"
    base = Literal("dax", entity)
    query = Literal("wug", entity)
    mode = index % 4
    prefix = f"If {entity} is dax, then {entity} is wug."
    available = mode in (0, 1)
    known = [base if mode == 0 else query.complement()] if available else []
    if mode == 0:
        prefix += f" {entity} is dax."
    elif mode == 1:
        prefix += f" {entity} is not wug."
    else:
        prefix += f" {entity} is quiet."
    return entity, base, query, prefix, known, available


def execute(count, out):
    checkpoint = out / "outcomes.jsonl"
    recorded = keyed(checkpoint) if checkpoint.exists() else {}
    corpus = BM25Index([
        EvidenceDocument(f"doc-{i}", f"Neril{i} is dax.", "constructed evidence bank", "phase4-v1")
        for i in range(count) if i % 4 == 2
    ])
    evaluation = {}
    for i in range(count):
        example_id = f"phase4-action-{i}"
        entity, base, query, prefix, facts, available = inputs(i)
        rule = Rule((base,), query, "link")
        verify = ForwardChainer(facts, [rule]).verify(query).status.value.title()
        split = "train" if i < 2 * count // 3 else "development"
        # The target is derived from the controlled evidence environment after actions are collected.
        evaluation[example_id] = (facts, rule, query, base, i % 4 == 2)
        if example_id in recorded:
            continue
        question = f"{entity} is wug."
        initial, direct_cost = reason(prefix, question, verify, SEED)
        revised, revise_cost = reason(prefix, question, verify, SEED, initial.candidate)
        hits = corpus.search(entity, top_k=1, budget=1)
        retrieved, retrieval_cost = initial, {}
        if hits:
            full_verdict = ForwardChainer([*facts, base], [rule]).verify(query).status.value.title()
            retrieved, retrieval_cost = reason(f"{prefix} {hits[0].text}", question, full_verdict, SEED)
        append(checkpoint, {
            "example_id": example_id, "split": split, "direct": initial.candidate,
            "confidence": initial.confidence, "visible_verifier": verify, "evidence_available": available,
            "retrieved": retrieved.candidate, "revised": revised.candidate, "retrieval_hit": bool(hits),
            "direct_cost": direct_cost, "retrieve_cost": retrieval_cost, "revise_cost": revise_cost,
            "model_revision": MODEL_BLOB, "corpus_hash": corpus.corpus_sha256,
        })
    return keyed(checkpoint), evaluation


def action_input(row):
    verify = row["visible_verifier"]
    return [row["confidence"], int(row["evidence_available"]), int(verify == row["direct"]),
            int(verify == "True"), int(verify == "False")]


def evaluate(rows, evaluation, output):
    gold = {}
    for key, (facts, rule, query, base, bank_has_premise) in evaluation.items():
        all_facts = [*facts, base] if bank_has_premise else facts
        gold[key] = ForwardChainer(all_facts, [rule]).verify(query).status.value.title()
    costs = {"ANSWER": 0.0, "RETRIEVE": 0.08, "REVISE": 0.12, "ABSTAIN": 0.30}
    fields = {"ANSWER": "direct", "RETRIEVE": "retrieved", "REVISE": "revised"}

    def oracle(key, row):
        return min(ACTIONS, key=lambda action: costs[action]
                   + (int(row[fields[action]] != gold[key]) if action in fields else 0))

    train = [(key, row) for key, row in rows.items() if row["split"] == "train"]
    dev = [(key, row) for key, row in rows.items() if row["split"] == "development"]
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=3, random_state=SEED)
    tree.fit([action_input(row) for _, row in train], [oracle(key, row) for key, row in train])
    checkpoint = Path("checkpoints/phase4/trajectory_controller.joblib")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tree, checkpoint)
    calibrator = joblib.load("checkpoints/phase3_monitors/MC02_calibrated_confidence.joblib")["model"]
    previous = joblib.load("checkpoints/phase3_controller/learned_controller.joblib")["model"]

    def actions(row):
        score = float(calibrator.transform([row["confidence"]])[0])
        state = ControlledState(score, int(row["evidence_available"]),
                                int(row["visible_verifier"] == row["direct"]), 0, 1, 1, 0)
        return {
            "fixed": threshold_action(state), "phase3_learned": masked_predictions(previous, [state])[0],
            "retrieval_first": "ANSWER" if row["evidence_available"] else "RETRIEVE",
            "trajectory_trained": tree.predict([action_input(row)])[0],
        }

    decisions = {}
    for key, row in dev:
        for policy, action in actions(row).items():
            decisions.setdefault(policy, []).append((key, row, action))
    metrics = {}
    common = set.intersection(*[
        {key for key, _, action in items if action in fields} for items in decisions.values()
    ])
    for policy, items in decisions.items():
        covered = [(key, row, action) for key, row, action in items if action in fields]
        correct = sum(row[fields[action]] == gold[key] for key, row, action in covered)
        metrics[policy] = {
            "coverage": len(covered) / len(items), "correct": correct,
            "accuracy_given_answer": correct / len(covered) if covered else None,
            "accuracy_on_shared_answers": (
                sum(row[fields[action]] == gold[key] for key, row, action in covered if key in common)
                / len(common) if common else None
            ),
            "actions": dict(Counter(action for _, _, action in items)),
            "retrieval_hits": sum(action == "RETRIEVE" and row["retrieval_hit"] for _, row, action in items),
            "introduced_errors": sum(row["direct"] == gold[key] != row[fields[action]]
                                     for key, row, action in covered),
            "corrected_errors": sum(row["direct"] != gold[key] == row[fields[action]]
                                    for key, row, action in covered),
            "abstained_despite_correct_direct": sum(action == "ABSTAIN" and row["direct"] == gold[key]
                                                    for key, row, action in items),
            "tokens": int(sum(
                cost.get("input_tokens", 0) + cost.get("output_tokens", 0) for _, row, action in items
                for cost in (row["direct_cost"], row.get(f"{action.lower()}_cost", {}))
            )),
            "mean_loss": float(np.mean([costs[action] + (int(row[fields[action]] != gold[key])
                                        if action in fields else 0) for key, row, action in items])),
        }
    (output / "evaluation.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    return {"run_id": "phase4-real-trajectory-pilot", "stage": "development_pilot",
            "model_revision": MODEL_BLOB, "seed": SEED, "train": len(train), "development": len(dev),
            "shared_answer_cases": len(common),
            "loss_costs": costs, "max_optional_actions": 1, "metrics": metrics,
            "controller_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/runs/phase4_regulation"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    traces, evaluation_data = execute(24, args.out)
    result = evaluate(traces, evaluation_data, args.out)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
