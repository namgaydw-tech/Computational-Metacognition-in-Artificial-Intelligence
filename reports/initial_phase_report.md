# Initial phase status report

This report records the initial execution on 14 December 2026. It distinguishes authored artifacts from executed experiments.

## Deliverables represented

Repository audit, charter, traceability matrix, protocol, critical foundations draft, theory/mechanism matrix, mathematical draft, scaffold, dependencies, ProofWriter fixture-tested ingestion, synthetic generator, verifier, frozen-Qwen implementation, CPU tests, trainable logistic monitor, pilot command, risk/decision/reproducibility documents, and GPU commands.

## Known blockers

The nine-slide proposal is absent. Qwen weights and ProofWriter raw data have not yet been downloaded. QLoRA, E01–E10 scientific runs, BM25 retrieval, controller training, calibration comparison, complete statistical evaluation, and manuscript results remain future work. Any generated pilot metrics validate plumbing only.

## Actual validation evidence

- `python -m pytest -q`: 8 passed in 3.93 seconds on Python 3.13.11 (CPU).
- `python -m compileall -q src scripts tests`: exit 0.
- Logistic plumbing pilot: 720 generated examples; 372 train; 120 development; seed 20261208. The run excluded verifier features and wrote `results/pilot/metrics.json`.
- Pilot metrics were Brier 0.000136, AUROC 1.0, AUPRC 1.0. These values are not scientific evidence: the deliberately simulated candidate features are strongly separable and no language model was involved.
- Qwen inference, raw ProofWriter ingestion, BM25, E01–E10, and GPU training were not executed.

## Methodological decisions

Contradictions use a non-explosive `CONFLICT` state. Dataset splits are theory-level. Gold proof traces remain outside inference packets. The trainable monitor has an explicit verifier-free feature path. Python 3.11 is specified for the local ML environment.

## Local Git commits

- `4a15b6c` — research protocol, philosophical foundations, reproducibility scaffold.
- `6328bcb` — reasoning, data, monitoring, Qwen/QLoRA scripts, and CPU tests.

Both commits are on `research/development`. They have not been pushed or merged.

## Next phase

Obtain the presentation, reconcile every slide with the protocol, create a Python 3.11 environment, acquire and hash ProofWriter, run the frozen-Qwen smoke test, implement fixed-corpus BM25 and regulation, then profile a small QLoRA pilot before choosing full-scale sample sizes.


