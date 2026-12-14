# Hardware feasibility report

Observed 14 December 2026: Dell G15 5535, 16,438,382,592 bytes physical RAM, NVIDIA GeForce RTX 4050 Laptop GPU with 6,141 MiB VRAM, driver 616.87, CUDA UMD 13.4, Windows, PowerShell 7.6.9, and Python 3.13.11. GPU was idle at inspection.

Phase II re-audit found 145.02 GB free on `D:` and 42.90 GB on `C:`. The active interpreter has PyTorch 2.15.0+cpu (`torch.version.cuda=None`, `torch.cuda.is_available()=False`), Transformers 5.17.0, scikit-learn 1.9.0, NumPy 2.4.5, tokenizers 0.23.2, and huggingface-hub 1.32.0. `datasets`, PEFT, Accelerate, bitsandbytes, and `nvcc` are absent. Only Python 3.13 is registered with the Python launcher.

Python 3.11 is the target because the ML/quantization ecosystem may lag Python 3.13. Frozen 1.5B inference is plausible in half precision or quantized form, but actual peak memory must be measured. QLoRA should begin with sequence length 512, microbatch 1, gradient accumulation 16, gradient checkpointing, paged optimizer where supported, and a small pilot. Windows quantization support must be tested rather than assumed; WSL2 is the documented fallback.

No Qwen weights or datasets were downloaded during the CPU-first initial run. Model training that has not run is not described as completed.

The installed NVIDIA driver exposes the GPU to `nvidia-smi`, but the active Python environment cannot use it. Installing a second CUDA-enabled PyTorch build into this interpreter without a compatibility plan risks breaking other projects. Phase II therefore preserves the environment and attempts frozen-model CPU inference. A separate Python 3.11 virtual environment remains the correct path for GPU work.

