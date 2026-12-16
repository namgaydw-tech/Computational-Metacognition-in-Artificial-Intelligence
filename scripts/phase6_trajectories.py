"""Collect alternative actions on structurally held-out development trajectories."""
import hashlib
import json
import time
from pathlib import Path

from retrieval import BM25Index, EvidenceDocument
from scripts.phase5_data import review_prompt
from scripts.phase5_exact import LABELS, REVISION, encode, open_base, score, write
from scripts.train_qlora import file_hash
from verification import ForwardChainer, Literal, Rule

OUT = Path("results/runs/phase6/trajectories")
TRAIN = ((0, 1), (1, 2), (2, 3), (0, 2), (1, 3), (0, 1, 2))
DEVELOPMENT = ((0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2, 3))
WORDS = ("amber", "calm", "gentle", "old", "quiet", "small", "round", "rough", "green", "bold", "light")
WIDTH = 224
BUDGETS = (0, WIDTH, 2 * WIDTH, 3 * WIDTH)


def make_cases(*, include_visible_logic=False):
    rows = []
    for family, shape in enumerate((*TRAIN, *DEVELOPMENT)):
        for lexical in range(3):
            shift = (family + 2 * lexical) % len(WORDS)
            traits = (*WORDS[shift:], *WORDS[:shift])
            for mode in range(8):
                index = len(rows)
                name = f"Vellum{index}"
                premises = [Literal(traits[i], name) for i in shape]
                bridge, goal, distractor = (Literal(traits[i], name) for i in (5, 6, 7))
                last = goal.complement() if mode in (1, 4, 6) else goal
                rules = ((Rule(tuple(premises), last),) if family < len(TRAIN) else
                         (Rule(tuple(premises[:-1]), bridge), Rule((bridge, premises[-1]), last)))
                early = premises if mode in (0, 1) else premises[:-1]
                if mode == 2:
                    early = [goal.complement()]
                if mode == 7:
                    early = [goal]
                facts = [*early, distractor]
                hidden = [premises[-1]] if mode in (3, 4, 6) else []
                found = premises[-1] if mode in (3, 4) else goal if mode == 6 else distractor if mode == 7 else None

                def phrase(literal):
                    return f"{literal.entity} is {'not ' if literal.negated else ''}{literal.predicate}"

                clauses = []
                for rule in rules:
                    body = " and ".join(phrase(value) for value in rule.antecedents)
                    head = phrase(rule.consequent)
                    clauses.append(f"If {body} then {head}." if family < len(TRAIN)
                                   else f"{head} whenever {body}.")
                evidence = " ".join([*(phrase(fact) + "." for fact in facts), *clauses])
                verify_started = time.perf_counter()
                verifier = ForwardChainer(facts, rules).verify(goal).status.value.title()
                verify_seconds = time.perf_counter() - verify_started
                target = ForwardChainer([*facts, *hidden], rules).verify(goal).status.value.title()
                rows.append({"example_id": f"phase6-vellum-{index}", "entity": name, "family": family,
                             "template_id": f"{family}-{lexical}", "mode": mode,
                             "split": "train" if family < len(TRAIN) else "development",
                             "evidence": evidence, "question": phrase(goal) + ".", "visible_verifier": verifier,
                             "verification_seconds": verify_seconds,
                             "evidence_available": verifier != "Unknown",
                             "document": phrase(found) + "." if found else None, "gold": target})
                if include_visible_logic:
                    rows[-1]["visible_logic"] = {
                        "facts": [(f.predicate, f.entity, f.negated) for f in facts],
                        "rules": [([(f.predicate, f.entity, f.negated) for f in r.antecedents],
                                   (r.consequent.predicate, r.consequent.entity, r.consequent.negated)) for r in rules],
                        "query": (goal.predicate, goal.entity, goal.negated),
                    }
    return rows


def main():
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training

    if (OUT / "manifest.json").is_file():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    records = make_cases()
    documents = [EvidenceDocument(row["example_id"], row["document"], "Phase VI controlled evidence", "phase6")
                 for row in records if row["document"]]
    bank = BM25Index(documents)
    targets = {row["example_id"]: row.pop("gold") for row in records}
    write(OUT / "initial_packets.jsonl", [{k: v for k, v in row.items() if k != "document"} for row in records])
    (OUT / "evaluation.json").write_text(json.dumps(targets, indent=2), encoding="utf-8")
    model, tokenizer = open_base()
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()

    def prompt(row, evidence=None, suffix=""):
        return (f"Evidence: {evidence or row['evidence']}\nClaim: {row['question']}\n"
                f"Output True, False, or Unknown.{suffix}")

    def infer(prompts, labels=LABELS):
        answers = []
        for start in range(0, len(prompts), 8):
            tick = time.perf_counter()
            batch = prompts[start:start + 8]
            lengths = encode(tokenizer, batch)["attention_mask"].sum(1)
            if int(lengths.max()) > WIDTH:
                raise ValueError("A prompt exceeds the declared optional token envelope")
            logits, _ = score(model, tokenizer, batch, labels, padding_width=WIDTH)
            seconds = (time.perf_counter() - tick) / len(batch)
            for p, tokens in zip(logits.softmax(1), lengths.tolist()):
                answers.append((labels[int(p.argmax())], p.tolist(),
                                {"input_tokens": tokens, "padded_input_slots": WIDTH,
                                 "output_tokens": 0, "forward_passes": 1, "latency_seconds": seconds}))
        return answers

    def cached(name, prompts, labels=LABELS):
        path = OUT / f"{name}.json"
        fingerprint = hashlib.sha256(json.dumps([REVISION, WIDTH, labels, prompts]).encode()).hexdigest()
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["inference_sha256"] != fingerprint or len(saved["rows"]) != len(prompts):
                raise ValueError(f"Wrong cached run contract for {name}")
            return saved["rows"]
        values = infer(prompts, labels)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"inference_sha256": fingerprint, "rows": values}), encoding="utf-8")
        temporary.replace(path)
        return values

    direct = cached("direct", [prompt(row) for row in records])
    revised = cached("revised", [prompt(row, suffix=f" Reconsider the proposed answer {d[0]}.")
                                for row, d in zip(records, direct)])
    repeat = [
        cached(f"repeat-{i}", [prompt(row, suffix=suffix) for row in records])
        for i, suffix in enumerate((" Check the premises before deciding.", " Check the counterexample and decide.",
                                    " Consider whether the evidence is sufficient."))
    ]
    hits = []
    for row in records:
        tick = time.perf_counter()
        result = bank.search(row["entity"], top_k=1, budget=1)
        hits.append((result[0].text if result else None, time.perf_counter() - tick))
    recovered = iter(cached("retrieved", [prompt(row, f"{row['evidence']} {doc}")
                                         for row, (doc, _) in zip(records, hits) if doc]))
    reviewed_model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False).eval()
    model = PeftModel.from_pretrained(reviewed_model, "checkpoints/qwen-phase5/FT02-V2").eval()
    reviews = cached("reviewed", [review_prompt(dict(row, candidate=d[0])) for row, d in zip(records, direct)],
                     ("Correct", "Incorrect"))
    outputs = []
    for i, (row, (doc, search_seconds), d, revision, review) in enumerate(zip(records, hits, direct, revised, reviews)):
        retrieved = next(recovered) if doc else (d[0], d[1], {})
        outputs.append({k: v for k, v in row.items() if k != "document"} | {
            "model_revision": REVISION, "direct": d[0], "confidence": max(d[1]), "direct_cost": d[2],
            "revised": revision[0], "revise_cost": revision[2],
            "retrieved": retrieved[0], "retrieve_cost": retrieved[2],
            "retrieval_hit": doc is not None, "latency_retrieve_search": search_seconds,
            "review_score": review[1][0], "review_cost": review[2],
            "repeat": [rows[i][0] for rows in repeat], "repeat_cost": [rows[i][2] for rows in repeat],
        })
    write(OUT / "outcomes.jsonl", outputs)
    (OUT / "manifest.json").write_text(json.dumps({
        "run_id": "phase6-template-disjoint-development", "revision": REVISION,
        "test_opened": False, "n": len(outputs), "padded_width": WIDTH,
        "padded_optional_token_budgets": BUDGETS, "corpus_sha256": bank.corpus_sha256,
        "outcomes_sha256": file_hash(OUT / "outcomes.jsonl"),
        "target_sha256": file_hash(OUT / "evaluation.json"),
        "elapsed_seconds": time.perf_counter() - began, "gpu": torch.cuda.get_device_name(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
