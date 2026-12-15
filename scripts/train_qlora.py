"""Local GPU QLoRA pilot for JSONL records with ``prompt`` and ``label`` fields."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/qwen-qlora-pilot"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA pilot requires CUDA; CPU execution is intentionally refused")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, quantization_config=quantization, device_map={"": 0}
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    from peft import get_peft_model

    model = get_peft_model(model, lora)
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
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=16, learning_rate=2e-4, fp16=True,
        gradient_checkpointing=True, logging_steps=1, eval_strategy="epoch",
        save_strategy="epoch", report_to="none", seed=args.seed,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
    )
    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train()
    validation = trainer.evaluate()
    peak = torch.cuda.max_memory_allocated()
    trainer.save_model()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "run_summary.json").write_text(
        json.dumps({"stage": "qlora_training_pilot", "model": args.model, "revision": args.revision,
                    "seed": args.seed, "metrics": train_result.metrics, "validation": validation,
                    "peak_allocated_bytes": peak, "max_length": args.max_length,
                    "effective_batch_size": 16, "quantization": "NF4 double quantization",
                    "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                    "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                    "validation_sha256": hashlib.sha256(args.validation.read_bytes()).hexdigest(),
                    "history": trainer.state.log_history}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

