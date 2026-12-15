"""Pilot fixed and learned regulation with matched action budgets and actual Qwen calls."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib

from controller import Action
from retrieval import BM25Index, EvidenceDocument
from scripts.run_ollama_real_pilot import MODEL, MODEL_BLOB, normalize_label, ollama
from scripts.train_phase3_controller import ControlledState, masked_predictions, threshold_action
from verification import ForwardChainer, Literal


@dataclass(frozen=True)
class Branch:
    evidence: str
    verifier: str
    candidate: str
    confidence: float


def rollout(initial, after_retrieval, revise, policy, calibrate, *, use_verifier=True,
            allow_revision=True):
    branch = initial
    budget = {"retrieval": 1, "revision": int(allow_revision)}
    steps = []
    previous = 0
    for _ in range(3):
        supports = not use_verifier or branch.verifier == branch.candidate
        conflict = use_verifier and branch.verifier == "Conflict"
        available = branch.verifier in {"True", "False", "Conflict"} if use_verifier else bool(branch.evidence)
        state = ControlledState(
            float(calibrate(branch.confidence)), int(available), int(supports),
            int(conflict), budget["retrieval"], budget["revision"], previous,
        )
        action = policy(state)
        step = {"action": action, "candidate": branch.candidate, "estimated_correctness": state.estimated_correctness,
                "verifier": branch.verifier if use_verifier else None}
        steps.append(step)
        if action == Action.ANSWER.value:
            return branch.candidate, steps
        if action == Action.ABSTAIN.value:
            return "Abstain", steps
        if action == Action.RETRIEVE.value and budget["retrieval"]:
            budget["retrieval"] = 0
            replacement, provenance = after_retrieval()
            step["retrieved"] = provenance
            if replacement:
                branch = replacement
            previous = 2
        elif action == Action.REVISE.value and budget["revision"]:
            budget["revision"] = 0
            branch, step["revision_cost"] = revise(branch)
            previous = 3
        else:
            raise RuntimeError(f"Action exceeds budget: {action}")
    raise RuntimeError("Policy did not terminate")


def reason(evidence: str, question: str, verifier: str, seed: int, previous=None):
    directive = "Return one label, True, False, or Unknown. Use Unknown if neither side follows."
    if previous:
        directive += f" Check and revise the earlier answer {previous} where warranted."
    prompt = f"{directive}\nEvidence: {evidence}\nQuestion: {question}"
    response = ollama({
        "model": MODEL, "prompt": prompt, "stream": False, "logprobs": True, "top_logprobs": 20,
        "options": {"seed": seed, "temperature": 0, "num_predict": 3},
    })
    candidate = normalize_label(response["response"])
    raw = {entry["token"]: entry["logprob"] for entry in response["logprobs"][0]["top_logprobs"]}
    present = math.exp(raw[candidate]) if candidate in raw else 0.0
    normalizer = sum(math.exp(raw[label]) for label in ("True", "False", "Unknown") if label in raw)
    if normalizer <= 0 or any(label not in raw for label in ("True", "False", "Unknown")):
        raise RuntimeError("Missing canonical-label probability")
    return Branch(evidence, verifier, candidate, present / normalizer), {
        "prompt": prompt, "input_tokens": response["prompt_eval_count"],
        "output_tokens": response["eval_count"], "latency_seconds": response["total_duration"] / 1e9,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/runs/phase3_regulation"))
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()
    learned = joblib.load("checkpoints/phase3_controller/learned_controller.joblib")["model"]
    calibrator = joblib.load("checkpoints/phase3_monitors/MC02_calibrated_confidence.joblib")["model"]
    calibrate = lambda p: calibrator.transform([p])[0]
    learned_policy = lambda state: masked_predictions(learned, [state])[0]
    configurations = (
        ("E05_fixed", threshold_action, calibrate, True, True),
        ("E06_no_calibration", threshold_action, float, True, True),
        ("E06_no_verifier", threshold_action, calibrate, False, True),
        ("E06_no_revision", threshold_action, calibrate, True, False),
        ("E08_learned", learned_policy, calibrate, True, True),
        ("intervention_low", threshold_action, lambda _: 0.1, True, True),
        ("intervention_high", threshold_action, lambda _: 0.95, True, True),
    )
    corpus = BM25Index([
        EvidenceDocument("case-0", "Neris is silver.", "constructed premise bank", "phase3-v1"),
        EvidenceDocument("case-1", "Vexa is not silver.", "constructed premise bank", "phase3-v1"),
    ])
    traces = []
    outcomes = []
    for index, entity in enumerate(("Neris", "Vexa", "Omri", "Pexi")):
        question = f"{entity} is silver."
        prefix = f"{entity} is quiet."
        initial, initial_cost = reason(prefix, question, "Unknown", args.seed)
        cache = {}

        def retrieve(cache=cache, entity=entity, prefix=prefix, question=question):
            if "retrieval" not in cache:
                hits = corpus.search(entity, top_k=1, budget=1)
                if hits:
                    hit = hits[0]
                    query = Literal("silver", entity)
                    fact = query.complement() if " is not " in hit.text else query
                    verdict = ForwardChainer([fact], []).verify(query).status.value.title()
                    branch, cost = reason(f"{prefix} {hit.text}", question, verdict, args.seed)
                    cache["retrieval"] = branch, {"document": hit.document_id, "sha256": hit.sha256, **cost}
                else:
                    cache["retrieval"] = None, {"document": None}
            return cache["retrieval"]

        def revise(branch, cache=cache, question=question):
            key = (branch.evidence, branch.candidate)
            if key not in cache:
                cache[key] = reason(branch.evidence, question, branch.verifier, args.seed, branch.candidate)
            return cache[key]

        for name, policy, transform, verifier_on, revision_on in configurations:
            terminal, steps = rollout(initial, retrieve, revise, policy, transform,
                                      use_verifier=verifier_on, allow_revision=revision_on)
            traces.append({"case": index, "configuration": name, "initial": initial.candidate,
                           "terminal": terminal, "steps": steps, "initial_cost": initial_cost})
        outcomes.append({"case": index, "target": ("True", "False", "Unknown", "Unknown")[index]})
    labels = {row["case"]: row["target"] for row in outcomes}
    metrics = {}
    for name, *_ in configurations:
        selected = [row for row in traces if row["configuration"] == name]
        answered = [row for row in selected if row["terminal"] != "Abstain"]
        metrics[name] = {
            "coverage": len(answered) / len(selected),
            "correct_answers": sum(row["terminal"] == labels[row["case"]] for row in answered),
            "actions": dict(Counter(step["action"] for row in selected for step in row["steps"])),
            "retrieval_hits": sum(bool(step.get("retrieved", {}).get("document"))
                                  for row in selected for step in row["steps"]),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    payloads = {"trajectories": traces, "evaluation_labels": outcomes, "metrics": {
        "model_revision": MODEL_BLOB, "seed": args.seed, "corpus_sha256": corpus.corpus_sha256,
        "stage": "controlled_evidence_development_pilot", "metrics": metrics,
    }}
    for name, payload in payloads.items():
        (args.output / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
