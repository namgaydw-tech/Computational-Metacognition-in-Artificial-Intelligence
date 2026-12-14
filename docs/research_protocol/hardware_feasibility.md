# Hardware feasibility report

Observed 14 December 2026: Dell G15 5535, 16,438,382,592 bytes physical RAM, NVIDIA GeForce RTX 4050 Laptop GPU with 6,141 MiB VRAM, driver 616.87, CUDA UMD 13.4, Windows, PowerShell 7.6.9, and Python 3.13.11. GPU was idle at inspection.

Python 3.11 is the target because the ML/quantization ecosystem may lag Python 3.13. Frozen 1.5B inference is plausible in half precision or quantized form, but actual peak memory must be measured. QLoRA should begin with sequence length 512, microbatch 1, gradient accumulation 16, gradient checkpointing, paged optimizer where supported, and a small pilot. Windows quantization support must be tested rather than assumed; WSL2 is the documented fallback.

No Qwen weights or datasets were downloaded during the CPU-first initial run. Model training that has not run is not described as completed.

