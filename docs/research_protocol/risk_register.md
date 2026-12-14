# Risk register

| ID | Risk | Consequence | Mitigation/status |
|---|---|---|---|
| R-001 | Original nine-slide proposal unavailable | Cannot verify slide-specific details | Rechecked Phase II attachment and global attachment store; only prompt text exists; preserve architecture and request actual file |
| R-002 | Python 3.13 local default | PyTorch/quantization incompatibility | Require Python 3.11 environment |
| R-003 | 6 GB VRAM | QLoRA OOM or slow training | 4-bit where supported, microbatch 1, accumulation, checkpointing; profile first |
| R-004 | Windows bitsandbytes limitations | Quantization unavailable | Prefer current supported Windows build; WSL2 fallback; never claim unrun training |
| R-005 | Pretraining contamination | Inflated benchmark performance | Synthetic held-out templates/entities; disclose ProofWriter contamination possibility |
| R-006 | Theory leakage | Invalid generalization | Split at theory/template level; hash and similarity audits |
| R-007 | Verifier label leakage | Trivial monitor/controller | Feature ablations; inference packet audit; no gold proof access |
| R-008 | Rationales unfaithful | Invalid mechanistic inference | Treat as outputs only; avoid introspective claims |
| R-009 | Unequal compute | Misleading gains | matched budgets and explicit cost reporting |
| R-010 | Small pilot overinterpretation | False scientific claim | label pilot; reserve final claims for preregistered runs |
| R-011 | Active PyTorch is CPU-only despite installed NVIDIA driver | Slow Qwen inference; no GPU memory measure | CPU pilot where feasible; create isolated Python 3.11 CUDA environment later |
| R-012 | ProofWriter release lacks an embedded license file | Redistribution ambiguity | record source/provenance; cite paper; verify inherited RuleTaker Apache-2.0 terms before redistributing |
| R-013 | Multi-token label scoring | Incorrect confidence from next-token-only extraction | score the complete conditional token sequence and normalize across labels; regression test |

