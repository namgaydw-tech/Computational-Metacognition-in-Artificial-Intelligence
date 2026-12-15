"""Constrained reasoning and self-evaluation on identical fresh development cases."""
import argparse
import json
import re
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from scripts.phase5_data import review_prompt
from scripts.phase5_exact import DATA, LABELS, REVISION, SHA256, encode, open_base, read, score
from scripts.train_qlora import file_hash

ARTIFACTS = Path("checkpoints/qwen-phase5")


def review_fields(model, tokenizer, candidates, gold, output):
    import torch

    counts = Counter()
    subset = []
    for row in candidates:
        label = gold[row["example_id"]]
        if counts[label] < 12:
            subset.append((row, label))
            counts[label] += 1
    report = {}
    for variant in ("FT00", "FT02-V2", "FT03"):
        if variant != "FT00":
            model.set_adapter(variant)
        totals = Counter()
        started = time.perf_counter()
        with model.disable_adapter() if variant == "FT00" else nullcontext(), torch.inference_mode():
            for start in range(0, len(subset), 8):
                batch = subset[start:start + 8]
                encoded = encode(tokenizer, [review_prompt(row) for row, _ in batch])
                completions = model.generate(**encoded, do_sample=False, max_new_tokens=18,
                                             pad_token_id=tokenizer.pad_token_id)
                decoded = tokenizer.batch_decode(completions[:, encoded["input_ids"].shape[1]:],
                                                  skip_special_tokens=True)
                for (row, label), text in zip(batch, decoded):
                    prediction = re.match(
                        r"^\s*(Correct|Incorrect)\s*;\s*(Sufficient|Insufficient)\s*;\s*(True|False|Unknown)\b",
                        text, flags=re.IGNORECASE,
                    )
                    success = row["candidate"] == label
                    totals["n"] += 1
                    totals["initially_incorrect"] += not success
                    if prediction is None:
                        totals["unparsed"] += 1
                        continue
                    judgment, support, correction = [value.title() for value in prediction.groups()]
                    totals["correctness_field_correct"] += judgment == ("Correct" if success else "Incorrect")
                    totals["sufficiency_field_correct"] += support == ("Insufficient" if label == "Unknown"
                                                                         else "Sufficient")
                    totals["label_field_correct"] += correction == label
                    totals["initially_incorrect_corrected"] += not success and correction == label
        report[variant] = {"unparsed": 0, "correctness_field_correct": 0, "sufficiency_field_correct": 0,
                           "label_field_correct": 0, "initially_incorrect_corrected": 0, **totals,
                           "seconds": time.perf_counter() - started}
    result = {"run_id": "phase5-e09-free-generation-review-fields", "model_revision": REVISION,
              "development_classes": counts, "test_opened": False, "variants": report}
    output.with_name("review_fields.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/phase5/adapters.json"))
    parser.add_argument("--joint-only", action="store_true", help="Append FT03 to an existing comparison")
    parser.add_argument("--review-fields-only", action="store_true")
    args = parser.parse_args()
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training

    candidates = [row for row in read(DATA / "candidates.jsonl") if row["split"] == "development"]
    gold = {row["example_id"]: row["gold"] for row in read(DATA / "gold.jsonl")}
    review_labels = ("Correct", "Incorrect")
    model, tokenizer = open_base()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False).eval()
    if args.review_fields_only:
        model = PeftModel.from_pretrained(model, ARTIFACTS / "FT02-V2", adapter_name="FT02-V2").eval()
        model.load_adapter(ARTIFACTS / "FT03", adapter_name="FT03")
        review_fields(model, tokenizer, candidates, gold, args.output)
        return
    prior = Path("checkpoints/qwen-phase4")
    model = PeftModel.from_pretrained(model, prior / "FT01", adapter_name="phase4-FT01").eval()
    probes = {}
    for old in ("FT01", "FT02"):
        if old == "FT02":
            model.load_adapter(prior / old, adapter_name=f"phase4-{old}")
        model.set_adapter(f"phase4-{old}")
        original = json.loads((prior / old / "run_summary.json").read_text())
        if file_hash(prior / old / "adapter_model.safetensors") != original["adapter_sha256"]:
            raise ValueError("Phase IV adapter checksum mismatch")
        case = read(Path("data/processed/phase4_qlora") / f"{old}_development.jsonl")[0]
        ids = tokenizer.apply_chat_template([{"role": "user", "content": case["prompt"]}],
                                            tokenize=True, add_generation_prompt=True)
        with torch.inference_mode():
            actual = int(model(torch.tensor([ids], device="cuda"), logits_to_keep=1).logits[0, -1].argmax())
        probes[old] = {"actual_top_token": actual, "recorded_top_token": original["reloaded_probe"]["token_id"],
                       "top_token_match": actual == original["reloaded_probe"]["token_id"],
                       "recorded_updated_tensors": original["updated_parameter_tensors"]}
    variants = ("FT03",) if args.joint_only else ("FT00", "FT01-V2", "FT02-V2")
    for variant in variants:
        if (ARTIFACTS / variant / "run_summary.json").is_file():
            model.load_adapter(ARTIFACTS / variant, adapter_name=variant)
    model.eval()
    predictions = {}
    for variant in variants:
        if variant != "FT00" and variant not in model.peft_config:
            continue
        if variant != "FT00":
            model.set_adapter(variant)
        trial = {}
        for task, labels in (("reasoning", LABELS), ("review", review_labels)):
            prompts = [row["prompt"] if task == "reasoning" else review_prompt(row) for row in candidates]
            targets = [gold[row["example_id"]] if task == "reasoning" else
                       ("Correct" if row["candidate"] == gold[row["example_id"]] else "Incorrect")
                       for row in candidates]
            starts = {}
            generation_ids = []
            for index, target in enumerate(targets):
                starts[target] = starts.get(target, 0) + 1
                if starts[target] <= (4 if task == "reasoning" else 6):
                    generation_ids.append(index)
            started = time.perf_counter()
            constrained, generated = [], []
            with model.disable_adapter() if variant == "FT00" else nullcontext():
                for start in range(0, len(prompts), 8):
                    logits, _ = score(model, tokenizer, prompts[start:start + 8], labels)
                    constrained.extend(labels[int(row.argmax())] for row in logits)
                generation = encode(tokenizer, [prompts[index] for index in generation_ids])
                with torch.inference_mode():
                    tokens = model.generate(**generation, do_sample=False, max_new_tokens=8,
                                            pad_token_id=tokenizer.pad_token_id)
                for answer in tokenizer.batch_decode(tokens[:, generation["input_ids"].shape[1]:],
                                                      skip_special_tokens=True):
                    match = re.match(r"^\s*(" + "|".join(labels) + r")\b", answer, re.IGNORECASE)
                    generated.append(match.group(1).title() if match else None)
            trial[task] = {
                "constrained_n": len(targets), "constrained_correct": sum(p == y for p, y in zip(constrained, targets)),
                "gold_counts": dict(Counter(targets)), "constrained_predicted_counts": dict(Counter(constrained)),
                "generation_n": len(generation_ids),
                "generation_unparsed": generated.count(None),
                "generation_correct": sum(value == targets[i] for i, value in zip(generation_ids, generated)),
                "constrained_correct_on_generation_subset": sum(constrained[i] == targets[i] for i in generation_ids),
                "seconds": time.perf_counter() - started,
            }
        predictions[variant] = trial
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"run_id": "phase5-e09-development", "revision": REVISION, "base_sha256": SHA256,
              "sealed_test_used": False, "phase4_reloaded_probe": probes,
              "candidate_backend": "frozen exact-source NF4", "scores": predictions}
    if args.joint_only:
        if "FT03" not in predictions:
            raise ValueError("FT03 completed adapter is missing")
        result = json.loads(args.output.read_text(encoding="utf-8"))
        result["scores"].update(predictions)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
