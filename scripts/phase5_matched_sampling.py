"""Compare generic sampling with the intact E10 pilot's per-theory forward-call schedule."""
import json
import time
from collections import Counter
from pathlib import Path

from scripts.phase5_exact import LABELS, REVISION, SEED, open_base, read, score
from scripts.phase5_trajectories import TEMPLATES, case
from scripts.train_qlora import file_hash

ROOT = Path("results/runs/phase5_trajectories_v2")


def main():
    import torch

    schedule_path = ROOT / "matched_compute_schedule.json"
    contract = json.loads(schedule_path.read_text(encoding="utf-8"))
    schedule = contract["per_case"]
    cases = []
    for index in range(48, 72):
        name, evidence, *_ = case(index)
        prompt = (f"Evidence: {evidence}\nClaim: {name} is {TEMPLATES[index // 6][-1]}.\n"
                  "Output True, False, or Unknown.")
        example = f"phase5-ravel-{index}"
        cases.append((index, example, prompt))
    if set(schedule) != {example for _, example, _ in cases}:
        raise ValueError("Call schedule must cover exactly the development theories")
    direct = {row["example_id"]: row["direct"] for row in read(ROOT / "outcomes.jsonl")
              if row["split"] == "development"}
    if direct.keys() != schedule.keys():
        raise ValueError("Schedule and observed direct outcomes cover different cases")
    votes = {example: [LABELS.index(direct[example])] for _, example, _ in cases}
    model, tokenizer = open_base()
    extra_tokens, extra_seconds = Counter(), Counter()
    counts = {}
    for key in ("review_tokens", "extra_tokens"):
        eligible = [(index, example, prompt) for index, example, prompt in cases if schedule[example][key] > 0]
        counts[key] = len(eligible)
        for start in range(0, len(eligible), 8):
            batch = eligible[start:start + 8]
            tick = time.perf_counter()
            logits, encoded = score(model, tokenizer, [prompt for _, _, prompt in batch], LABELS)
            seconds = (time.perf_counter() - tick) / len(batch)
            for (index, example, _), values, mask in zip(batch, logits, encoded["attention_mask"]):
                generator = torch.Generator().manual_seed(SEED + 2 * index + int(key == "extra_tokens"))
                votes[example].append(int(torch.multinomial((values / 0.7).softmax(0), 1, generator=generator)))
                extra_tokens[example] += int(mask.sum())
                extra_seconds[example] += seconds
    targets = json.loads((ROOT / "evaluation.json").read_text(encoding="utf-8"))
    # Counter preserves insertion order, so a tied vote retains the first-order label.
    correct = {example: LABELS[Counter(labels).most_common(1)[0][0]] == targets[example]
               for example, labels in votes.items()}
    token_cost, time_cost = contract["token_cost"], contract["time_cost"]
    utility = sum(2 * success - 1 - token_cost * extra_tokens[example] - time_cost * extra_seconds[example]
                  for example, success in correct.items()) / len(cases)
    result = {
        "run_id": "phase5-call-matched-categorical-sampling-development", "stage": "development diagnostic",
        "revision": REVISION, "seed": SEED, "temperature": 0.7, "schedule_sha256": file_hash(schedule_path),
        "development": len(cases), "test_opened": False, "extra_calls": sum(counts.values()),
        "correct": sum(correct.values()), "coverage": 1.0, "selective_risk": 1 - sum(correct.values()) / len(cases),
        "mean_utility": utility, "optional_input_tokens": sum(extra_tokens.values()),
        "optional_batch_amortized_seconds": sum(extra_seconds.values()),
        "integrated_scheduled_optional_tokens": sum(sum(cost.values()) for cost in schedule.values()),
    }
    Path("results/phase5/matched_sampling.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
