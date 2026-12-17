# Development reproducibility appendix

Phase VIII derives its documents from archived development aggregates. Existing checkpoints and protocol files remain the reference for the original runs.

| Claim or artifact | Primary record | Inputs and execution |
| --- | --- | --- |
| Reasoning, candidate-source review and crossed-bootstrap effects | [Paired results](../../results/phase6/paired_development.json) | [Scorer](../../scripts/phase6_score.py), [statistics](../../scripts/phase6_statistics.py), local score ledgers under `results/runs/phase6/scores-<seed>`. The aggregate binds the development packet and includes per-seed confusion, depth, and free-format diagnostics. |
| Phase V calibration and logistic monitor | [Monitor metrics](../../results/phase5/monitors/metrics.json), [temperature analysis](../../results/phase5/temperature.json) | [Reproduction commands](phase5_execution_state.md). Binary correctness calibration and multiclass temperature scaling have separate targets. |
| Closed replay, case-level forwards and costs | [Regulation aggregate](../../results/phase6/regulation.json) | [Trajectories](../../scripts/phase6_trajectories.py), [policy replay](../../scripts/phase6_regulation.py), local input, target and outcome ledgers under `results/runs/phase6/trajectories`. Archived costs cover abstention, search, revision, optional padded input and verification. |
| Live matched rehearsal and fault exercise | [Live](../../results/phase6/closeout_live.json), [faults](../../results/phase6/closeout_faults.json), [integrity](../../results/phase6/closeout_integrity.json) | [Closeout verifier](../../scripts/phase6_closeout_verify.py), [technical record](../../reports/phase6_closeout_technical_appendix.md). Optional unpadded totals are 15,097 and 13,491. Timing is separately measured. |
| Leakage remediation and Phase V replay | [Remediation](phase6_leakage_incident.md), [audit](../../results/phase6/leakage_audit.json), [reproduction](../../results/phase6/phase5_reproduction.json) | [Audit code](../../scripts/phase6_leakage_audit.py), [collection reproduction](phase6_phase5_reproduction.md). Historical inputs are retained and corrected features have separate provenance. |
| Adapter training, hardware, checkpoints and logs | [Model-training record](phase8_model_training.md) | Ignored checkpoints are required for full local integrity checks. Tracked aggregates suffice to rebuild the manuscripts. |

From the repository root with Python and Matplotlib installed, regenerate the tables and figures. Use Tectonic to build the A4 manuscript and widescreen meeting PDF.

~~~powershell
python -m scripts.phase8_manuscript_assets
$build = Join-Path (Get-Location) 'output/pdf'
Push-Location manuscript
tectonic --outdir $build phase8_development_manuscript.tex
tectonic --outdir $build phase8_supervisor_presentation.tex
Pop-Location
~~~

Run the integrity checks from the root with the original ignored development artifacts in place. The historical leakage audit rebuilds derived features from exposed inputs. The integrity verifiers may rewrite aggregate metadata with identical contents.

~~~powershell
$env:PYTHONPATH='src'
python -m pytest -q
python -m ruff check .
python -m compileall -q src scripts tests
python -m scripts.phase6_leakage_audit
python -m scripts.verify_phase5_artifacts
python -m scripts.phase6_verify --require-all
python -m scripts.phase6_closeout_verify
git diff --check
~~~

Training command lines, resume contracts, loss curves, and execution metadata remain in the original phase records. Unit checks, model-load smoke checks, pilots, development replications, and rehearsals retain their own stage labels. [Training record](phase8_model_training.md) · [Custodian packet](phase8_independent_custodian_handoff.md)
