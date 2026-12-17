# Computational Metacognition in Artificial Intelligence

Research repository for the IIT Kanpur RISE Winter Research Internship 2026.

The project asks whether an artificial system can estimate the reliability of its own first-order reasoning and use that estimate to choose among `ANSWER`, `RETRIEVE`, `REVISE`, and `ABSTAIN`. The operational target is **functional computational metacognition**—not consciousness, subjective awareness, or genuine understanding.

## Public distribution and local artifacts

The source, aggregate results, figures and manuscript are in Git. The Phase II item-level ProofWriter pilot ledgers, local model weights, derived data and run logs are stored separately. The Phase II summary remains in the repository.

Restore the original Phase II ledgers to `results/phase2_ollama_pilot/` from the private research archive before running the historical leakage audit or exact Phase III reconstruction. Collecting a new pilot does not reproduce the original ledgers. The standard software tests can run from a fresh checkout. The real-release ingestion test requires the separately acquired upstream development file.

Model revision, training lineage and local artifact checks are in the [reproducibility appendix](docs/research_protocol/phase8_reproducibility.md). Historical commit identifiers embedded in run records describe the original execution history. Confirmatory cases remain in independent custody scope under the [frozen handoff](docs/research_protocol/phase8_independent_custodian_handoff.md).

## Current scope

The Phase VIII development package includes the [manuscript PDF](output/pdf/phase8_development_manuscript.pdf), [editable source and supplements](manuscript/README.md), [supervisor discussion](reports/phase8_supervisor_discussion_2026-12-18.md), and [completion report](reports/phase8_completion.md). Confirmatory execution remains a separate stage awaiting [verified custody and a certified parent-template adapter](docs/research_protocol/phase8_independent_custodian_handoff.md).

The repository also contains:

- a research charter, protocol, traceability matrix, risk register, and decision log;
- a critical philosophical foundation and theory-to-mechanism mapping;
- a mathematical formulation tied to the implementation;
- an open-world forward-chaining verifier with explicit negation and conflict states;
- a theory-level synthetic dataset generator with proof traces;
- ProofWriter JSONL ingestion and provenance hashing;
- a lazy-loading frozen Qwen2.5-1.5B-Instruct baseline;
- metacognitive features and a trainable logistic correctness estimator;
- CPU-compatible unit tests and a deterministic pilot command.

The [proposal reconciliation](docs/research_protocol/proposal_reconciliation.md) uses the researcher's nine-slide transcription. The original PPTX remained unavailable.

## Quick start (CPU)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
pytest -q
python scripts/run_pilot.py --output results/pilot
```

After acquiring ProofWriter V2020.12.3, reproduce the real data audit and local Ollama contingency pilot with:

```powershell
python scripts/audit_proofwriter.py --root data/raw/proofwriter/proofwriter-dataset-V2020.12.3 --output results/data_audit/proofwriter_v2020_12_3.json
python scripts/prepare_proofwriter_manifests.py --root data/raw/proofwriter/proofwriter-dataset-V2020.12.3 --output data/processed/proofwriter_manifests --seed 20261208
$env:PYTHONPATH='src'
python scripts/run_ollama_real_pilot.py --proofwriter-root data/raw/proofwriter/proofwriter-dataset-V2020.12.3 --output results/phase2_ollama_pilot --agreement-samples 3
```

The Ollama run is explicitly a quantized contingency configuration, not the exact Hugging Face E01 baseline.

## Local GPU environment and frozen baseline

Use Python 3.11. On Windows, install a PyTorch build compatible with the locally supported CUDA runtime, then:

```powershell
pip install -r requirements/gpu.txt
python scripts/run_qwen_smoke.py --model Qwen/Qwen2.5-1.5B-Instruct --device cuda
```

The Qwen command downloads model weights and is therefore not run automatically. QLoRA is an extension (E09), not a replacement for the frozen baseline (E01–E06). See [hardware feasibility](docs/research_protocol/hardware_feasibility.md) and [protocol](docs/research_protocol/protocol.md).

## Scientific integrity

Generated pilot artifacts are labeled as pilot results. Test labels and evaluation-only proof traces are not exposed to inference components. All final thresholds must be selected on development data and frozen before the final test. Negative and inconclusive outcomes are retained.

