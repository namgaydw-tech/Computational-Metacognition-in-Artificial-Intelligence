"""Produce label-free paired decisions from an unchanged base and a bank of adapters."""
import argparse
import json
import re
import time
from contextlib import nullcontext
from pathlib import Path

from scripts.phase5_data import review_prompt
from scripts.phase5_exact import DATA, LABELS, REVISION, encode, open_base, read, score, write
from scripts.train_qlora import file_hash

VARIANTS = ("FT01-V2", "FT02-V2", "FT03")
RUNS = Path("results/runs/phase6")
REVIEW = ("Correct", "Incorrect")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", help="Integer training seed or historical")
    parser.add_argument("--shared-only", action="store_true")
    args = parser.parse_args()
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training

    destination = RUNS / f"scores-{args.seed}"
    destination.mkdir(parents=True, exist_ok=True)
    cases = [row for row in read(DATA / "inputs_inference.jsonl") if row["split"] == "development"]
    answer_path = Path("data/processed/phase6_audit/phase5_frozen_answers.jsonl")
    shared = {r["example_id"]: r for r in read(answer_path) if r["split"] == "development"}
    packets = [dict(case, candidate=shared[case["example_id"]]["candidate"]) for case in cases]
    model, tokenizer = open_base()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False).eval()
    hashes = {}
    for variant in VARIANTS:
        path = (Path("checkpoints/qwen-phase5") / variant if args.seed == "historical" else
                Path("checkpoints/qwen-phase6") / variant / args.seed)
        summary = json.loads((path / "run_summary.json").read_text(encoding="utf-8"))
        digest = file_hash(path / "adapter_model.safetensors")
        if digest != summary["adapter_sha256"] or summary["optimizer_steps"] != 24:
            raise ValueError(f"Incomplete or changed adapter {path}")
        hashes[variant] = digest
        if variant == VARIANTS[0]:
            model = PeftModel.from_pretrained(model, path, adapter_name=variant).eval()
        else:
            model.load_adapter(path, adapter_name=variant)

    def active(variant):
        if variant == "FT00":
            return model.disable_adapter()
        model.set_adapter(variant)
        return nullcontext()

    def classify(prompts, labels):
        scores = []
        for start in range(0, len(prompts), 8):
            logits, _ = score(model, tokenizer, prompts[start:start + 8], labels)
            scores.extend(logits.softmax(1).tolist())
        return scores

    def generate(prompts, labels):
        generations = []
        for start in range(0, len(prompts), 8):
            encoded = encode(tokenizer, prompts[start:start + 8])
            with torch.inference_mode():
                tokens = model.generate(**encoded, do_sample=False, max_new_tokens=8,
                                        pad_token_id=tokenizer.pad_token_id)
            for completion in tokenizer.batch_decode(tokens[:, encoded["input_ids"].shape[1]:],
                                                     skip_special_tokens=True):
                match = re.match(r"^\s*(" + "|".join(labels) + r")\b", completion, flags=re.IGNORECASE)
                generations.append(match.group(1).title() if match else None)
        return generations

    reason_prompts = [case["prompt"] for case in cases]
    sample = set(range(0, len(cases), 6))
    candidates = {"archived_frozen": [(r["candidate"], r["normalized_label_probabilities"][r["candidate"]])
                                      for r in (shared[c["example_id"]] for c in cases)]}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    variants = ("FT00", *VARIANTS)
    for variant in variants:
        path = destination / f"reason-{variant}.jsonl"
        if path.is_file():
            payload = read(path)
        else:
            with active(variant):
                probabilities = classify(reason_prompts, LABELS)
                parsed = iter(generate([p for i, p in enumerate(reason_prompts) if i in sample], LABELS))
                payload = [{"example_id": case["example_id"], "probabilities": p,
                            "candidate": LABELS[max(range(len(LABELS)), key=p.__getitem__)],
                            **({"generated": next(parsed)} if i in sample else {})}
                           for i, (case, p) in enumerate(zip(cases, probabilities))]
            write(path, payload)
        candidates[variant] = [(r["candidate"], max(r["probabilities"])) for r in payload]
    for variant in variants:
        producers = ("archived_frozen",) if args.shared_only else tuple(candidates)
        cached_scores = {}
        for producer in producers:
            path = destination / f"review-{variant}--{producer}.jsonl"
            if path.is_file():
                continue
            answers = candidates[producer]
            trial = packets if producer == "archived_frozen" else [
                dict(case, candidate=answer) for case, (answer, _) in zip(cases, answers)
            ]
            prompts = [review_prompt(row) for row in trial]
            with active(variant):
                missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in cached_scores))
                cached_scores.update(zip(missing, classify(missing, REVIEW)))
                probabilities = [cached_scores[prompt] for prompt in prompts]
                parsed = iter(generate([p for i, p in enumerate(prompts) if i in sample], REVIEW)
                              if producer == "archived_frozen" else ())
                write(path, [{"example_id": case["example_id"], "candidate": answer, "label_confidence": confidence,
                              "p_correct": p[0], "judged_correct": p[0] >= p[1],
                              **({"generated": next(parsed)} if producer == "archived_frozen" and i in sample else {})}
                             for i, (case, (answer, confidence), p) in enumerate(zip(cases, answers, probabilities))])
    (destination / "manifest.json").write_text(json.dumps({
        "run_id": f"phase6-score-{args.seed}", "model_revision": REVISION, "adapter_hashes": hashes,
        "inference_packet_sha256": file_hash(DATA / "inputs_inference.jsonl"),
        "archived_frozen_answers_sha256": file_hash(answer_path),
        "gpu": torch.cuda.get_device_name(), "peak_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds_in_this_invocation": time.perf_counter() - started,
        "n": len(cases), "test_opened": False, "batch_size": 8, "deterministic_decoding": True,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
