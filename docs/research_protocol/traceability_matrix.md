# Requirements traceability matrix

| Requirement | Design artifact | Implementation/test | Current status |
|---|---|---|---|
| First-order frozen Qwen | Protocol §5; architecture | `reasoner/qwen.py`; smoke script | Implemented, model run pending download |
| Confidence, entropy, agreement | Mathematical framework §2 | `monitoring/features.py`; unit tests | CPU verified |
| Calibrated correctness estimate | Protocol E07 | `training/correctness.py`; pilot | Logistic pilot executable |
| Symbolic forward chaining | Architecture; contradiction policy | `verification/engine.py`; verifier tests | CPU verified |
| Open-world True/False/Unknown | Mathematical framework §3 | verifier and synthetic generator tests | CPU verified |
| Explicit contradiction handling | Decision D-003 | `TruthStatus.CONFLICT` tests | CPU verified |
| BM25 fixed-corpus retrieval | Protocol E05 | `retrieval/bm25.py`; provenance/budget tests | Implemented, E05 integration pending |
| Four regulation actions | Protocol E05/E08 | `controller/policy.py`; retry-limit tests | Threshold policy implemented |
| ProofWriter ingestion | Data protocol | real V2020.12.3 audit and schema test | Validated on official data |
| Theory-level split | Data protocol | `data/synthetic.py`; leakage tests | CPU verified |
| E01–E06 preserved | Experimental protocol | configuration registry planned | Specified, not executed |
| E07 monitor training | Experimental protocol | pilot script | Lightweight CPU pilot |
| E08 controller training | Experimental protocol | planned | Not yet implemented |
| E09 QLoRA extension | Experimental protocol | exact GPU plan | Blocked pending environment/model run |
| Philosophical analysis | Foundations review/matrix | literature documents | Draft with verified bibliography |
| Original nine slides read | Proposal requirement | recursive attachment/repository access check | Blocked: file absent |
| Actual Qwen outputs | Phase II | quantized Ollama pilot logs | Contingency executed; exact HF baseline blocked |
| Genuine monitor data | E07 prerequisite | 13 actual-output feature rows | Too small for defensible training |

Status language distinguishes implementation from execution and final scientific validation.

