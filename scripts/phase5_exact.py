"""Prepare untouched theories and score frozen exact-source Qwen NF4 in batches."""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

from scripts.download_phase4_weights import REVISION, SHA256
from scripts.train_qlora import file_hash

DATA = Path("data/processed/phase5")
MODEL = Path("data/cache/models/Qwen2.5-1.5B-Instruct")
LABELS = ("True", "False", "Unknown")
SEED = 20261216


def write(path, records):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def prepare():
    from data.proofwriter_logic import verify_question
    from scripts.collect_phase4 import PRIOR, ROOT, sample
    from verification import ForwardChainer

    previous = (*PRIOR, Path("results/runs/phase4_cohort/inference.jsonl"))
    cases = sample(ROOT, [row for path in previous for row in read(path)], 8)
    DATA.mkdir(parents=True, exist_ok=True)
    packet, targets, verification = [], [], []
    for case, gold, item, question in cases:
        try:
            result = (verify_question(item, question) if item else
                      ForwardChainer(question.facts, question.rules).verify(question.query))
            verdict = result.status.value.title()
        except (KeyError, ValueError):
            verdict = "Unavailable"
        prompt = (f"Evidence: {case['evidence']}\nClaim: {case['question']}\n"
                  "Using only this evidence, output True, False, or Unknown.")
        packet.append({**case, "prompt": prompt})
        targets.append({"example_id": case["example_id"], "gold": gold})
        verification.append({"example_id": case["example_id"], "verifier": verdict})
    for name, records in (("inputs_inference.jsonl", packet), ("gold.jsonl", targets),
                          ("verified_evidence.jsonl", verification)):
        path = DATA / name
        if path.is_file() and read(path) != records:
            raise ValueError(f"Prepared records would overwrite a different manifest: {path}")
        if not path.is_file():
            write(path, records)
    legacy = DATA / "inputs.jsonl"
    if legacy.is_file() and [{key: value for key, value in row.items() if key != "verifier"}
                            for row in read(legacy)] != packet:
        raise ValueError("Legacy and audited model prompt packets differ")
    print(f"Prepared {len(packet)} sampled theories")


def open_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    actual = file_hash(MODEL / "model.safetensors")
    if actual != SHA256:
        raise ValueError("Exact checkpoint failed its hash gate")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True,
                                              bnb_4bit_compute_dtype=dtype),
    ).eval()
    return model, tokenizer


def encode(tokenizer, prompts, padding_width=None):
    rendered = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                               add_generation_prompt=True) for prompt in prompts]
    padding = {"padding": True} if padding_width is None else {"padding": "max_length", "max_length": padding_width}
    return tokenizer(rendered, add_special_tokens=False, return_tensors="pt", **padding).to("cuda")


def score(model, tokenizer, prompts, labels, padding_width=None):
    import torch

    tokens = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
    if any(len(ids) != 1 for ids in tokens):
        raise ValueError("This scorer requires one canonical token per label")
    encoded = encode(tokenizer, prompts, padding_width)
    with torch.inference_mode():
        logits = model(**encoded, logits_to_keep=1).logits[:, -1, :].float()[:, [ids[0] for ids in tokens]]
    return logits.cpu(), encoded


def collect():
    import torch

    packet_path = DATA / "inputs_inference.jsonl"
    rows = read(packet_path)
    if any({"gold", "correct", "proof", "verifier"} & row.keys() or row["split"] == "test" for row in rows):
        raise ValueError("Prohibited information in inference input")
    output = DATA / "candidates.jsonl"
    prior = read(output) if output.is_file() else []
    if len(prior) > len(rows) or any(
        row["revision"] != REVISION or any(row[key] != value for key, value in source.items())
        for source, row in zip(rows, prior)
    ):
        raise ValueError("Saved candidates differ from the current manifest")
    if len(prior) == len(rows) and (DATA / "collection.json").exists():
        print(f"Verified existing collection of {len(prior)} candidates")
        return
    if any("verifier" in row for row in prior):
        raise ValueError("Normalize the legacy packet metadata before resuming a partial run")
    model, tokenizer = open_base()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with output.open("a", encoding="utf-8") as stream:
        for start in range(len(prior) // 8 * 8, len(rows), 8):
            batch = rows[start:start + 8]
            logits, encoded = score(model, tokenizer, [row["prompt"] for row in batch], LABELS)
            for offset, (row, logit, mask) in enumerate(zip(batch, logits, encoded["attention_mask"])):
                if start + offset < len(prior):
                    continue
                generator = torch.Generator().manual_seed(SEED + start + offset)
                p = logit.softmax(0)
                samples = torch.multinomial((logit / 0.7).softmax(0), 2, replacement=True,
                                            generator=generator).tolist()
                candidate = LABELS[int(p.argmax())]
                stream.write(json.dumps({
                    **row, "candidate": candidate, "revision": REVISION, "backend": "HF exact-source NF4",
                    "label_logits": logit.tolist(), "normalized_label_probabilities": dict(zip(LABELS, p.tolist())),
                    "predictive_entropy": -sum(float(q) * math.log(float(q)) for q in p if q > 0),
                    "sample_agreement": 1.0 if len(set(samples)) == 1 else 0.5,
                    "samples": [LABELS[index] for index in samples], "input_tokens": int(mask.sum()),
                }) + "\n")
            stream.flush()
    (DATA / "collection.json").write_text(json.dumps({
        "run_id": "phase5-exact-nf4", "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(),
        "n": len(rows), "revision": REVISION, "checkpoint_sha256": SHA256,
        "packet_sha256": file_hash(packet_path), "candidates_sha256": file_hash(output),
        "prompt_protocol": "single canonical first token per class", "seed": SEED, "batch_size": 8,
        "gpu": torch.cuda.get_device_name(), "seconds": time.perf_counter() - started,
        "allocated_peak_bytes": torch.cuda.max_memory_allocated(),
        "agreement": "two categorical draws from the same three canonical logits at temperature 0.7",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "collect"))
    {"prepare": prepare, "collect": collect}[parser.parse_args().action]()
