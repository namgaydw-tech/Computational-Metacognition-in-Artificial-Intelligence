# Exact local GPU commands

Run from the repository root in PowerShell. Python 3.11 must already be installed.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements/gpu.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
pytest -q
python scripts/run_qwen_smoke.py --model Qwen/Qwen2.5-1.5B-Instruct --device cuda
```

After creating leak-audited JSONL files whose records contain `prompt` and `label`, run the QLoRA pilot:

```powershell
python scripts/train_qlora.py --train data/processed/qlora_train.jsonl --validation data/processed/qlora_calibration.jsonl --output checkpoints/qwen-qlora-pilot --model Qwen/Qwen2.5-1.5B-Instruct --max-length 512 --epochs 1 --seed 20261208
```

Record `nvidia-smi` before and during the run. If 4-bit loading fails on native Windows, use WSL2 with the same repository and commands; do not fall back to an unquantized run without first estimating memory. The checkpoint is a pilot artifact until evaluated against frozen and compute-matched baselines.

