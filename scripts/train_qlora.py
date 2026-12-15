"""Local GPU QLoRA pilot for JSONL records with ``prompt`` and ``label`` fields."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path


def file_hash(path: Path) -> str:
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/qwen-qlora-pilot"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--max-eval-examples", type=int, default=0)
    parser.add_argument("--validation-steps", type=int, default=0)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--seed-initialization", action="store_true")
    args = parser.parse_args()
    contract = {key: value for key, value in vars(args).items()
                if key not in {"train", "validation", "output", "resume_from_checkpoint"}}
    contract["train_sha256"] = file_hash(args.train)
    contract["validation_sha256"] = file_hash(args.validation)
    contract_path = args.output / "resume_contract.json"
    checkpoint = args.resume_from_checkpoint
    if checkpoint is not None:
        if checkpoint.resolve().parent != args.output.resolve() or (
            not contract_path.is_file() or json.loads(contract_path.read_text(encoding="utf-8")) != contract
        ):
            raise ValueError("Checkpoint output directory, configuration or data hashes differ")
        for name in ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json",
                     "rng_state.pth"):
            if not (checkpoint / name).is_file():
                raise ValueError(f"Checkpoint is missing {name}")
        if args.max_steps > 0:
            state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
            if state["global_step"] >= args.max_steps:
                raise ValueError("Checkpoint already reached the training step cap")
    elif contract_path.exists():
        raise ValueError("A run contract already exists. Use its saved checkpoint or a new output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    git_environment = {key: value for key, value in os.environ.items()
                       if not key.upper().startswith("GIT_CONFIG_")}
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True, env=git_environment,
    ).strip()

    import torch
    from accelerate.utils import extract_model_from_parallel
    from datasets import load_dataset
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
    )
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA pilot requires CUDA; CPU execution is intentionally refused")
    free_before, total_memory = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=amp_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, quantization_config=quantization, device_map={"": 0}
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False
    lora = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    if args.seed_initialization:
        set_seed(args.seed)
    model = get_peft_model(model, lora)
    initial = {name: p.detach().cpu().clone() for name, p in model.named_parameters()
               if p.requires_grad}
    dataset = load_dataset(
        "json", data_files={"train": str(args.train), "validation": str(args.validation)}
    )

    def tokenize(example):
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": example["prompt"]}],
            tokenize=True, add_generation_prompt=True,
        )
        completion = tokenizer.encode(example["label"], add_special_tokens=False)
        completion.append(tokenizer.eos_token_id)
        if len(prefix) + len(completion) > args.max_length:
            raise ValueError("Increase max length or prepare shorter cases to preserve all evidence")
        return {"input_ids": prefix + completion, "labels": [-100] * len(prefix) + completion}

    tokenized = dataset.map(tokenize, remove_columns=dataset["train"].column_names)
    if args.max_eval_examples:
        tokenized["validation"] = tokenized["validation"].select(
            range(min(args.max_eval_examples, len(tokenized["validation"])))
        )
    # Retain only prompt tokens to compare the two separately instantiated adapters.
    probe = tokenized["validation"][0]
    prompt_ids = torch.tensor([[token for token, label in zip(probe["input_ids"], probe["labels"])
                                if label == -100]], device="cuda")
    schedule = ({"eval_strategy": "steps", "save_strategy": "steps",
                 "eval_steps": args.validation_steps, "save_steps": args.validation_steps,
                 "load_best_model_at_end": True, "metric_for_best_model": "eval_loss",
                 "save_total_limit": 3} if args.validation_steps else
                {"eval_strategy": "epoch", "save_strategy": "epoch"})
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accumulation, learning_rate=2e-4,
        bf16=amp_dtype == torch.bfloat16, fp16=amp_dtype == torch.float16,
        gradient_checkpointing=True, logging_steps=1,
        report_to="none", seed=args.seed, include_num_input_tokens_seen=True, **schedule,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] if args.validation_steps else None,
    )
    train_result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    validation = trainer.evaluate()
    if not math.isfinite(validation["eval_loss"]) or not math.isfinite(train_result.training_loss):
        raise RuntimeError("Non-finite training or validation loss")
    changed = [name for name, p in model.named_parameters() if name in initial
               and not torch.equal(p.detach().cpu(), initial[name])]
    if not changed:
        raise RuntimeError("No trainable parameter changed")
    model = extract_model_from_parallel(model, keep_fp32_wrapper=False).eval()
    expected_adapter = {key: value.detach().cpu().clone()
                        for key, value in get_peft_model_state_dict(model).items()}
    with torch.inference_mode():
        probe_before_save = model(prompt_ids).logits[0, -1].float().cpu()
    peak = torch.cuda.max_memory_allocated()
    trainer.save_model()
    adapter_weights = args.output / "adapter_model.safetensors"
    base = model.unload()
    if hasattr(base, "peft_config"):
        del base.peft_config
    reloaded = PeftModel.from_pretrained(base, args.output).eval()
    loaded_adapter = get_peft_model_state_dict(reloaded)
    if set(loaded_adapter) != set(expected_adapter) or any(
        not torch.equal(expected_adapter[key], value.detach().cpu())
        for key, value in loaded_adapter.items()
    ):
        raise RuntimeError("Reloaded adapter tensor values differ from the trained adapter")
    with torch.inference_mode():
        probe_after_reload = reloaded(prompt_ids).logits[0, -1].float().cpu()
    # Quantized inference permits small rounding differences, adapter tensor equality is exact.
    torch.testing.assert_close(probe_before_save, probe_after_reload, rtol=0.01, atol=0.005)
    max_difference = (probe_before_save - probe_after_reload).abs().max().item()
    top_two = probe_before_save.topk(2).values
    if (top_two[0] - top_two[1]).item() > 2 * max_difference:
        assert probe_before_save.argmax() == probe_after_reload.argmax()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run_summary.json").write_text(
        json.dumps({"stage": "qlora_training_pilot", "run_id": args.output.name,
                    "git_commit": source_commit,
                    "model": args.model, "revision": args.revision,
                    "seed": args.seed, "seeded_adapter_initialization": args.seed_initialization,
                    "metrics": train_result.metrics, "validation": validation,
                    "optimizer_steps": trainer.state.global_step,
                    "best_checkpoint": trainer.state.best_model_checkpoint,
                    "training_examples": len(tokenized["train"]),
                    "validation_examples": len(tokenized["validation"]),
                    "peak_allocated_bytes": peak, "max_length": args.max_length,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "free_before_bytes": free_before, "total_gpu_bytes": total_memory,
                    "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "elapsed_seconds": time.perf_counter() - started,
                    "effective_batch_size": args.accumulation, "quantization": "NF4 double quantization",
                    "compute_dtype": str(amp_dtype), "optimizer": str(training_args.optim),
                    "lora": {"rank": 8, "alpha": 16, "dropout": 0.05,
                             "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
                    "trainable_parameters": sum(p.numel() for p in initial.values()),
                    "updated_parameter_tensors": len(changed),
                    "processed_input_tokens": trainer.state.num_input_tokens_seen,
                    "adapter_sha256": file_hash(adapter_weights),
                    "base_sha256": file_hash(Path(args.model) / "model.safetensors")
                    if (Path(args.model) / "model.safetensors").is_file() else None,
                    "reloaded_probe": {"token_id": int(probe_after_reload.argmax()),
                                       "before_token_id": int(probe_before_save.argmax()),
                                       "exact_adapter_tensor_match": True,
                                       "max_absolute_logit_difference": max_difference,
                                       "absolute_tolerance": 0.005, "relative_tolerance": 0.01},
                    "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                    "validation_sha256": hashlib.sha256(args.validation.read_bytes()).hexdigest(),
                    "history": trainer.state.log_history}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

