"""Evaluate actual alternative actions on new held-out constructed NF4 theories."""
import argparse
import json
import time
from pathlib import Path

from retrieval import BM25Index, EvidenceDocument
from scripts.phase5_exact import LABELS, REVISION, open_base, score, write
from verification import ForwardChainer, Literal, Rule

OUT = Path("results/runs/phase5_trajectories")
TEMPLATES = (
    ("amber", "quiet", "swift"), ("gentle", "young", "bright"),
    ("round", "calm", "warm"), ("small", "solid", "green"),
    ("tall", "kind", "blue"), ("soft", "old", "white"),
    ("rough", "short", "red"), ("light", "broad", "clean"),
    ("square", "sharp", "cool", "smooth"), ("dark", "happy", "neat", "dry"),
    ("fresh", "faint", "dull", "hard"), ("clear", "loud", "bold", "plain"),
)


def case(index):
    name = f"Ravel{index}"
    template = index // 6
    chain = [Literal(property_name, name) for property_name in TEMPLATES[template]]
    a, q = chain[0], chain[-1]
    mode = index % 6
    right = [*chain[1:-1], q.complement() if mode == 1 else q]
    pairs = list(zip(chain[:-1], right))
    rules = [Rule((left,), end) for left, end in pairs]

    def phrase(literal):
        return f"{name} is {'not ' if literal.negated else ''}{literal.predicate}"

    if template < 8:
        prefix = " ".join(f"If {phrase(left)} then {phrase(end)}." for left, end in pairs)
    else:
        prefix = " ".join(f"{phrase(end)} whenever {phrase(left)}." for left, end in reversed(pairs))
    facts = [a] if mode in (0, 1) else [q.complement()] if mode == 2 else []
    if facts:
        prefix += f" {phrase(facts[0])}."
    else:
        prefix += f" {name} is striped."
    retrievable = mode in (3, 4)
    addition = q.complement() if mode == 4 else a
    verifier = ForwardChainer(facts, rules).verify(q).status.value.title()
    target = ForwardChainer([*facts, addition] if retrievable else facts, rules).verify(q).status.value.title()
    return name, prefix, bool(facts), verifier, target, phrase(addition) + "." if retrievable else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    from peft import PeftModel, prepare_model_for_kbit_training

    model, tokenizer = open_base()
    cases = [case(index) for index in range(72)]
    bank = BM25Index([EvidenceDocument(f"p5-{name}", doc, "controlled corpus", "phase5")
                      for name, _, _, _, _, doc in cases if doc])
    observed, targets = [], {}

    def prompts(index, actual, suffix=""):
        name = cases[index][0]
        query = TEMPLATES[index // 6][-1]
        return f"Evidence: {actual}\nClaim: {name} is {query}.\nOutput True, False, or Unknown.{suffix}"

    def run(prompt_list):
        answers = []
        for start in range(0, len(prompt_list), 8):
            tick = time.perf_counter()
            logits, encoded = score(model, tokenizer, prompt_list[start:start + 8], LABELS)
            seconds = (time.perf_counter() - tick) / len(logits)
            for row, mask in zip(logits.softmax(1), encoded["attention_mask"]):
                answers.append((LABELS[int(row.argmax())], float(row.max()),
                                {"input_tokens": int(mask.sum()), "latency_seconds": seconds}))
        return answers

    direct = run([prompts(i, value[1]) for i, value in enumerate(cases)])
    revised = run([prompts(i, value[1], f" Review candidate {direct[i][0]} against the evidence.")
                   for i, value in enumerate(cases)])
    # Repeated reasoning uses a fresh model forward pass and the same one-extra-call cap.
    repeats = run([prompts(i, value[1], " Check entailment and contradiction before deciding.")
                   for i, value in enumerate(cases)])
    hits = [bank.search(value[0], top_k=1, budget=1) for value in cases]
    indices = [i for i, hit in enumerate(hits) if hit]
    recovered = dict(zip(indices, run([prompts(i, f"{cases[i][1]} {hits[i][0].text}") for i in indices])))
    from scripts.phase5_data import review_prompt

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False).eval()
    model = PeftModel.from_pretrained(model, "checkpoints/qwen-phase5/FT02-V2").eval()
    review_inputs = [review_prompt({"evidence": value[1], "question": f"{value[0]} is {TEMPLATES[i // 6][-1]}.",
                                    "candidate": direct[i][0]}) for i, value in enumerate(cases)]
    review_results = []
    for start in range(0, len(review_inputs), 8):
        tick = time.perf_counter()
        logits, encoded = score(model, tokenizer, review_inputs[start:start + 8], ("Correct", "Incorrect"))
        seconds = (time.perf_counter() - tick) / len(logits)
        review_results.extend((float(row[0]), {"input_tokens": int(mask.sum()), "latency_seconds": seconds})
                              for row, mask in zip(logits.softmax(1), encoded["attention_mask"]))
    args.out.mkdir(parents=True, exist_ok=True)
    for i, (_, _, available, verifier, gold, _) in enumerate(cases):
        recovered_label, _, recovered_cost = recovered.get(i, (direct[i][0], direct[i][1], {}))
        example_id = f"phase5-ravel-{i}"
        targets[example_id] = gold
        observed.append({
            "example_id": example_id, "split": "train" if i < 48 else "development",
            "template_id": i // 6, "evidence_mode": i % 6,
            "direct": direct[i][0], "confidence": direct[i][1], "visible_verifier": verifier,
            "review_score": review_results[i][0], "review_cost": review_results[i][1],
            "evidence_available": available, "retrieved": recovered_label, "revised": revised[i][0],
            "repeat": repeats[i][0], "retrieval_hit": bool(hits[i]), "direct_cost": direct[i][2],
            "retrieve_cost": recovered_cost, "revise_cost": revised[i][2], "repeat_cost": repeats[i][2],
            "model_revision": REVISION, "corpus_hash": bank.corpus_sha256,
        })
    write(args.out / "outcomes.jsonl", observed)
    (args.out / "evaluation.json").write_text(json.dumps(targets, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
