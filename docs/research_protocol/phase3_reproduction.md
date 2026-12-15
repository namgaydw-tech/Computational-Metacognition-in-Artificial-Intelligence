# Phase III reproduction

Run from the checkout root in PowerShell. Results with prompts and evaluation labels stay in ignored local paths. The analysis run starts from the saved complete original candidate collection.

```powershell
$env:PYTHONPATH = 'src'
$proofwriterRoot = 'data/raw/proofwriter/proofwriter-dataset-V2020.12.3'
$analysisRun = 'results/runs/phase3_exclusion_corrected'
# Run recovery only when the destination does not exist.
python -m scripts.recover_phase3_cohort --destination $analysisRun
python -m scripts.collect_phase3_candidates --proofwriter-root $proofwriterRoot --output $analysisRun --exclude-inference results/phase2_ollama_pilot/inference.jsonl --exclude-synthetic --agreement-samples 2 --seed 20261208
python -m scripts.audit_phase3_candidates --run $analysisRun --dataset $proofwriterRoot
python -m scripts.train_phase3_monitors --features data/processed/phase3_audited/monitor_features.jsonl
python -m scripts.train_phase3_controller --output results/runs/phase3_controller_reproduction --checkpoints checkpoints/phase3_controller_reproduction
python -m scripts.run_phase3_comparisons --run $analysisRun
python -m scripts.run_phase3_regulation --output results/runs/phase3_regulation_interventions
python -m scripts.prepare_phase3_qlora --run $analysisRun
```

Ollama must already expose the recorded Q4_K_M model locally. The comparison script resumes saved critiques. For the full analysis audit, compare its checksums and configuration with the retained summary before fitting.

For the CUDA environment, use the official [PyTorch wheels](https://pytorch.org/get-started/previous-versions/), [NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html), and [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization) documentation.

```powershell
python -m venv .venv-gpu
$gpuPython = '.venv-gpu/Scripts/python.exe'
& $gpuPython -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
& $gpuPython -m pip install transformers==4.57.6 peft==0.18.1 accelerate==1.12.0 datasets==4.4.2 bitsandbytes==0.49.2
& $gpuPython -m scripts.check_phase3_cuda
$revision = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
$modelCache = 'data/cache/models/Qwen2.5-1.5B-Instruct'
hf download Qwen/Qwen2.5-1.5B-Instruct --revision $revision --local-dir $modelCache
# If the Hub transport stalls, resume a pinned HTTPS download:
# ./scripts/download_phase3_qwen.ps1
Get-FileHash -Algorithm SHA256 "$modelCache/model.safetensors"
# Execute after matching the recorded model SHA-256 and passing the CUDA smoke checks.
foreach ($objective in 'FT01','FT02') {
    & $gpuPython -m scripts.train_qlora --model $modelCache --revision $revision --train "data/processed/phase3_qlora/${objective}_train.jsonl" --validation "data/processed/phase3_qlora/${objective}_development.jsonl" --max-length 768 --max-steps 4 --output "checkpoints/qwen-phase3/$objective"
}
```

Run the validation suite with system Python and the test dependencies installed. Use `python -m pytest -q`, `ruff check .`, `python -m compileall -q src scripts tests` and `git diff --check`.

`scripts/run_phase3_qlora_after_download.ps1` provides the same integrity-gated training invocation and can wait on the task's downloader process ID. Inspect the cache's `download.stderr.log` and `qlora.stderr.log` plus the separate FT01 and FT02 checkpoint summaries. Avoid running a second training process against the same output paths.
