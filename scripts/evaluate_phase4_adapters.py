"""Paired E09 development evaluation using the exact revision loaded in NF4."""
import argparse
import gc
import json
import re
import time
from collections import Counter
from pathlib import Path

from scripts.train_qlora import file_hash

REASONING_LABEL = re.compile(r"^\s*(true|false|unknown)\b", re.IGNORECASE)
REVIEW_LABEL = re.compile(r"^\s*(correct|incorrect)\b", re.IGNORECASE)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, default=Path("checkpoints/qwen-phase4"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/phase4_qlora"))
    parser.add_argument("--out", type=Path, default=Path("results/runs/phase4_e09"))
    parser.add_argument("--limit", type=int, default=18)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    root_hash = file_hash(args.model / "model.safetensors")
    from scripts.download_phase4_weights import REVISION, SHA256

    if root_hash != SHA256:
        raise ValueError("Unexpected base checkpoint hash")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tasks = {task: read(args.data / f"{task}_development.jsonl")[:args.limit]
             for task in ("FT01", "FT02")}
    traces = []
    device = torch.device("cuda")
    variants = ("FT00_bf16", "FT00", "FT01", "FT02")
    for name in variants:
        if name == "FT00_bf16":
            model = AutoModelForCausalLM.from_pretrained(
                args.model, device_map={"": 0}, dtype=torch.bfloat16,
            ).eval()
        elif name == "FT00":
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(
                args.model, device_map={"": 0},
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
            ).eval()
        elif name == "FT01":
            model = PeftModel.from_pretrained(model, args.adapters / name, adapter_name=name).eval()
        elif name == "FT02":
            model.load_adapter(args.adapters / name, adapter_name=name)
            model.set_adapter(name)
        for task, cases in tasks.items():
            pattern = REASONING_LABEL if task == "FT01" else REVIEW_LABEL
            for index, case in enumerate(cases):
                encoded = tokenizer.apply_chat_template(
                    [{"role": "user", "content": case["prompt"]}], tokenize=True,
                    add_generation_prompt=True, return_tensors="pt", return_dict=True,
                ).to(device)
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**encoded, max_new_tokens=20, do_sample=False,
                                            pad_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize()
                input_tokens = encoded["input_ids"].shape[-1]
                new_tokens = output[0, input_tokens:]
                answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
                parsed = pattern.match(answer)
                traces.append({"variant": name, "task": task, "index": index,
                               "answer": answer, "label": parsed[1].lower() if parsed else None,
                               "input_tokens": input_tokens, "output_tokens": len(new_tokens),
                               "latency_seconds": time.perf_counter() - started})
    metrics = {}
    for name in variants:
        metrics[name] = {}
        for task, cases in tasks.items():
            selected = [row for row in traces if row["variant"] == name and row["task"] == task]
            targets = [case["label"].split(";")[0].lower() for case in cases]
            metrics[name][task] = {
                "n": len(cases), "correct": sum(row["label"] == target for row, target in zip(selected, targets)),
                "target_counts": dict(Counter(targets)),
                "unparsed": sum(row["label"] is None for row in selected),
                "tokens": sum(row["input_tokens"] + row["output_tokens"] for row in selected),
                "latency_seconds": sum(row["latency_seconds"] for row in selected),
            }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "inference.json").write_text(json.dumps(traces, indent=2), encoding="utf-8")
    (args.out / "metrics.json").write_text(json.dumps({"run_id": "phase4-e09-development",
        "base_revision": REVISION, "base_sha256": root_hash,
        "quantization": "NF4 in the matched adapter comparison, separate unquantized BF16 arm",
        "test_opened": False, "metrics": metrics}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
