"""Re-score the complete historical NF4 collection with its original prompt order."""
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from scripts.phase5_data import review_prompt
from scripts.phase5_exact import DATA, LABELS, REVISION, open_base, read, score
from scripts.phase6_trajectories import OUT, WIDTH
from scripts.train_qlora import file_hash


def main():
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training

    source = DATA / "candidates.jsonl"
    cases = read(DATA / "inputs_inference.jsonl")
    historical = read(source)
    if ([r["example_id"] for r in cases] != [r["example_id"] for r in historical] or
        any(row["split"] == "test" for row in cases)):
        raise ValueError("The historical packet order or partition differs")
    model, tokenizer = open_base()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    max_difference = 0.0
    discrepancies = Counter()
    for start in range(0, len(cases), 8):
        logits, _ = score(model, tokenizer, [row["prompt"] for row in cases[start:start + 8]], LABELS)
        for row, values in zip(historical[start:start + 8], logits.softmax(1).tolist()):
            candidate = LABELS[max(range(len(LABELS)), key=values.__getitem__)]
            if candidate != row["candidate"]:
                discrepancies[row["split"]] += 1
            max_difference = max(max_difference, *(abs(value - row["normalized_label_probabilities"][label])
                                                    for label, value in zip(LABELS, values)))
    Path("results/phase6/phase5_reproduction.json").write_text(json.dumps({
        "run_id": "phase6-phase5-nf4-collection-reproduction", "stage": "development reproduction",
        "model_revision": REVISION, "gpu": torch.cuda.get_device_name(),
        "elapsed_seconds": time.perf_counter() - started, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cases": len(cases), "candidate_agreement": len(cases) - sum(discrepancies.values()),
        "disagreements_by_split": discrepancies, "maximum_class_probability_change": max_difference,
        "historical_candidate_sha256": file_hash(source), "test_opened": False,
    }, indent=2), encoding="utf-8")
    trajectories = read(OUT / "outcomes.jsonl")
    cases = [next(r for r in trajectories if r["split"] == "development" and r["mode"] == mode)
             for mode in range(8)]

    def latency(prompts, labels):
        score(model, tokenizer, prompts[:1], labels, padding_width=WIDTH)
        torch.cuda.synchronize()
        single = []
        for prompt in prompts:
            tick = time.perf_counter()
            score(model, tokenizer, [prompt], labels, padding_width=WIDTH)
            torch.cuda.synchronize()
            single.append(time.perf_counter() - tick)
        tick = time.perf_counter()
        score(model, tokenizer, prompts, labels, padding_width=WIDTH)
        torch.cuda.synchronize()
        return {"serial_median_seconds": statistics.median(single), "serial_seconds": single,
                "batch_seconds": time.perf_counter() - tick}

    reason = latency([f"Evidence: {r['evidence']}\nClaim: {r['question']}\nOutput True, False, or Unknown."
                      for r in cases], LABELS)
    model = PeftModel.from_pretrained(prepare_model_for_kbit_training(model, use_gradient_checkpointing=False).eval(),
                                      "checkpoints/qwen-phase5/FT02-V2").eval()
    review = latency([review_prompt(dict(r, candidate=r["direct"])) for r in cases], ("Correct", "Incorrect"))
    Path("results/phase6/latency_rehearsal.json").write_text(json.dumps({
        "run_id": "phase6-latency-rehearsal", "test_opened": False,
        "selection": "first development example in each of eight declared evidence modes",
        "batch_size": 8, "padded_width": WIDTH, "reasoning": reason, "review": review,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
