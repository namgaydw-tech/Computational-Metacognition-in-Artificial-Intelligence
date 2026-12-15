"""Run hardware smoke tests before starting any QLoRA experiment."""

from __future__ import annotations

import json
import platform


def main() -> None:
    import accelerate
    import bitsandbytes as bnb
    import peft
    import torch
    import transformers

    assert torch.cuda.is_available()
    torch.manual_seed(20261208)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(16, 32, device="cuda", requires_grad=True)
    layer = torch.nn.Linear(32, 16, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        activations = layer(x)
    activations.float().square().mean().backward()
    assert activations.dtype == torch.float16 and torch.isfinite(x.grad).all().item()
    quantized = bnb.nn.Linear4bit(32, 16, compute_dtype=torch.float16, quant_type="nf4").cuda()
    x_quant = torch.randn(16, 32, device="cuda", requires_grad=True)
    quantized(x_quant).float().square().mean().backward()
    assert torch.isfinite(x_quant.grad).all().item()
    torch.cuda.synchronize()
    print(json.dumps({
        "stage": "hardware_smoke", "python": platform.python_version(), "os": platform.platform(),
        "device": torch.cuda.get_device_name(), "cuda_runtime": torch.version.cuda,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "peft": peft.__version__, "accelerate": accelerate.__version__, "bitsandbytes": bnb.__version__,
        "free_bytes": free, "total_bytes": total, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "fp16_forward_backward": True, "nf4_forward_backward": True,
    }, indent=2))


if __name__ == "__main__":
    main()
