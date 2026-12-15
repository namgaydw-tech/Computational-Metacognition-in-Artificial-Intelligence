# Phase IV reproduction

Run from the repository root. This workflow uses recovered Phase III artifacts and the released ProofWriter data. All item-level logs, labels and model weights remain in ignored paths.

~~~powershell
$env:PYTHONPATH = 'src'
python -m scripts.audit_phase3_candidates --run results/runs/phase3_exclusion_corrected --dataset data/raw/proofwriter/proofwriter-dataset-V2020.12.3 --output data/processed/phase4_reproduced
.venv-gpu/Scripts/python.exe -m scripts.check_phase3_cuda
python -m scripts.collect_phase4 --per-cell 2
python -m scripts.run_phase4_regulation
python -m scripts.replay_phase4_critique
python -m scripts.analyze_phase4
~~~

Collect through the original Ollama Q4_K_M artifact. The new cohort uses one example per theory, is grouped by official split and release folder, and excludes the old normalized contexts. Selection is deterministic first eligible within each stratum, without verifier filtering. The two agreement draws and direct model output remain frozen. A failed call can be retried with the same manifest.

The exact Qwen workflow uses the existing isolated environment. Its transport accepts only the specified HTTP ranges and promotes the complete file after SHA-256 verification. The runner also verifies six tokenizer and configuration Git blob IDs against the pinned upstream revision. See the [official Qwen revision](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) and [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization).

~~~powershell
python -u -m scripts.download_phase4_weights --workers 12
./scripts/run_phase4_training.ps1
python -m scripts.plot_phase4_training
.venv-gpu/Scripts/python.exe -m scripts.evaluate_phase4_integration --model data/cache/models/Qwen2.5-1.5B-Instruct
~~~

FT01 and FT02 use separate prompted training targets. The pilot uses four optimizer steps, microbatch one, accumulation four, 640-token limit, NF4 double quantization, LoRA rank 8 and alpha 16 on query/key/value/output projections, AdamW with learning rate 0.0002, gradient checkpointing and seed 20261208. Validation is limited to 12 development cases in each run. The fixed-step budget supplies the stopping condition. The trainer records processed tokens, losses, memory, updated tensors, hashes, and verifies reloaded adapter weights and a prompt-only logit probe. The E09 evaluator compares frozen BF16, frozen NF4, FT01 and FT02 on development. These are pilot budgets.

Run repository checks with system Python.

~~~powershell
python -m pytest -q
ruff check .
python -m compileall -q src scripts tests
git diff --check
~~~
