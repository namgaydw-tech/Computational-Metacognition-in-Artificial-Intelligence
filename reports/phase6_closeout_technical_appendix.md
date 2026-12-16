# Phase VI closeout technical appendix

## Verification and information flow

The baseline is development commit `31e29fd`. The existing Phase VI verification script checks 432 archived first-order predictions and their probability reproduction, constrained E09 counts, the 96-case regulation ledger, all nine seed-specific adapter hashes and 24-step summaries, historical refits, and the protocol's canonical text hash. The 130-entry incident audit derives symbolic verdicts from visible evidence. Numerically identical values do not rehabilitate the old label-derived construction. Raw legacy caches and their original provenance remain archival.

The dependency chain for current work is visible evidence → normalized reasoner labels → candidate → FT02 or separately calibrated correctness estimate → fitted action values → optional retrieval or revision. The two correctness inputs are forecasts about the initial candidate. The policy estimates terminal values and uses the FT02 score in its primary arm. Calibration coefficients are reported as a distinct historical comparator and never replace the frozen FT02 policy input. The frozen ridge model was fitted using the 144 training trajectories. The live executor receives visible facts and rules by schema, performs fresh symbolic verification and searches the independent rehearsal evidence bank only after selecting retrieval. Targets are physically separate files, opened only after inference publication and hash validation. The old Phase II verifier-feature claims and raw Phase III gold-derived annotations remain superseded as documented in the incident report. Current statistics and plots are downstream evaluations of clean inference records and may use labels for scoring.

## Reproducibility

To reproduce the authorized source-pool audit without loading held-out records into the research process, run the isolated-mode worker below. The first command derives hashes for older development replay inputs from their versioned generator. The second command reads existing label-free locators, hashes the reserved files as bytes and writes aggregates. No held-out outcomes are decoded.

~~~powershell
$env:PYTHONPATH='src'
python -m scripts.phase6_exposure_fingerprints
python -I -S scripts/phase6_source_metadata.py
python -m scripts.phase6_inventory
~~~

For a genuine receipt, pass the out-of-band receipt digest to the existing inventory command. The receipt pins both sealed dataset and enrolled sample-manifest hashes. Its exclusion file is a mapping with one nonempty fingerprint list per split, using the keys training, calibration, development and rehearsal. The local gate checks digest equality, counts and collisions. Custodian authentication and near-duplicate semantics are separate evidence.

Run these commands from the repository root. Use clean output paths for new rehearsal versions. The frozen run directory rejects alteration to its checkpoint contract and refuses to overwrite a finalized run.

```powershell
$env:PYTHONPATH='src'
python -m pytest -q
python -m ruff check .
python -m compileall -q src scripts tests
python -m scripts.phase6_leakage_audit
python -m scripts.verify_phase5_artifacts
python -m scripts.phase6_verify --require-all
python -m scripts.phase6_closeout prepare
.\.venv-gpu\Scripts\python.exe -m scripts.phase6_closeout execute --stop-after 12
.\.venv-gpu\Scripts\python.exe -m scripts.phase6_closeout execute
python -m scripts.phase6_closeout evaluate
.\.venv-gpu\Scripts\python.exe -m scripts.phase6_closeout execute --name faults --inject
python -m scripts.phase6_closeout evaluate --name faults
python -m scripts.phase6_inventory
python -m scripts.phase6_closeout_verify
git diff --check
```

The metadata-only preflight is `python -m scripts.phase6_inventory --expected-receipt-sha256 <custodian-supplied-sha256>`. The independent custodian should place `receipt.json` and `exclusions.json` in `data/processed/confirmatory_metadata`. Each case record carries only common-normalization SHA-256 digests `sample`, `theory`, `template`, and `normalized_instance`. The custodian supplies the dataset release, normalization version, sealed manifest SHA-256, exclusion SHA-256, protocol SHA-256, identity and attestations for structural and near-duplicate checks. The exclusion inventory covers training, calibration, development and rehearsal. The validator verifies unique IDs and theory/instance fingerprints, no fingerprint overlap, and the 960-case, 120-family and eight-cases-per-family bounds. Independently establishing semantic and near-duplicate coverage requires the custodian's attested canonicalization. No sealed item can enter the rehearsal CLI.

The final execution command is pending. A custodian-approved runner must bind the real sealed corpus and opaque strata, then write and finalize an authorized inference ledger before a separately authorized scorer mounts targets. The present command sequences intentionally implement development-only rehearsal and metadata validation. The primary rehearsal uses the unchanged v1 estimand with the existing padded width, first-order confidence mask, observed forward matching and missing-output accounting. Fault injection discards one terminal result in each arm after charging its computation. A run-wide infrastructure or prompt-envelope failure stops publication and preserves the atomic checkpoint. The already archived E09 generation diagnostics and secondary analysis remain separate from the live primary run. A discrete sign-flip rehearsal uses all assignments across the four independent families. The prospective protocol specifies Monte Carlo sign flips when exact enumeration is infeasible.

The final binding must register the opaque row order and content checksums for packets, corpus and offline targets. The fixture currently enforces one reviewed action at most after the FT02 pass, two optional 224-position forwards total, at most one BM25 hit, earliest-vote tie resolution and categorical repeated decisions at temperature .7 with per-case seed derivation from 20261222. Eligible omissions remain errors. Internal faults and non-eligible abstention remain separate states. This live rehearsal does not establish the reliability of the future real cohort loader or retention of all secondary outputs from that loader.

The pinned tokenizer independently reproduced canonical single-token IDs `True=2514`, `False=4049`, `Unknown=13790`, `Correct=33092` and `Incorrect=40468`. Normalization is within the applicable three- or two-label set. The common coverage gate uses initial maximum label probability. The review model estimates candidate correctness from its two-label distribution. The separate historic logistic probability calibrator and the fitted action-value model are independently identified by local artifact hashes. Their roles are distinct.

[Protocol](../docs/research_protocol/phase6_confirmatory_protocol.md) · [Protocol hash](../docs/research_protocol/phase6_confirmatory_protocol.sha256.json) · [Run registry](../results/phase6/run_registry.json) · [Incident report](../docs/research_protocol/phase6_leakage_incident.md) · [Development analysis and E01–E10 mapping](../docs/research_protocol/phase6_development_results.md)
