# Computational Metacognition in Artificial Intelligence

**Integrating Philosophical Theories of Cognition with Empirical Reasoning Systems**

Namgay D Wangchuk · Supervisor Prof. Lalit Saraswat

IIT Kanpur · RISE Winter Research Internship 2026

[Manuscript PDF](output/pdf/phase8_development_manuscript.pdf) · [Editable manuscript](manuscript/README.md) · [Supervisor presentation](output/pdf/phase8_supervisor_presentation.pdf) · [Completion report](reports/phase8_completion.md)

The development study asks when estimating the reliability of an answer helps a reasoning system decide whether to answer, retrieve evidence, revise or abstain. **Phase VIII consolidated the development results, mathematical analysis, and philosophical argument.** Confirmatory evaluation remains pending under the [frozen protocol and custody procedure](docs/research_protocol/phase8_independent_custodian_handoff.md).

## What we built and how it works

1. The pinned Qwen2.5-1.5B-Instruct baseline produces a first-order entailment label from a question and visible evidence. TRUE, FALSE and UNKNOWN are semantic outcomes. ABSTAIN is a controller action.
2. The monitoring layer can estimate whether the proposed answer is correct. It can use declared signals from the reasoner or a symbolic verifier. The largest probability in a multiclass distribution is **class confidence**. The estimated probability that a particular answer is right is a **correctness estimate**.
3. A budgeted controller selects `ANSWER`, `RETRIEVE`, `REVISE` or `ABSTAIN`. BM25 retrieval changes the evidence only after retrieval is selected. Replay compares policies with the same starting candidates and explicit costs.
4. QLoRA adapts the model for reasoning only, correctness review only, or both. The archive contains **14 trained adapters**, including two Phase IV pilots, three Phase V development runs, and nine Phase VI seeded replications.

The philosophical framework draws on Pylyshyn, Piccinini, Chalmers, van Gelder, Flavell, and Nelson–Narens to distinguish correctness assessment, monitoring, and control. Reviewing a fixed or self-produced candidate establishes behavior at the system interface. Privileged access to internal reasoning remains unresolved. [System architecture](docs/architecture/system.md) · [Philosophical argument matrix](docs/philosophical_foundations/phase8_argument_matrix.md) · [Mathematical appendix](manuscript/mathematical_appendix.tex)

## Work completed

| Phase | Work and record |
| --- | --- |
| I–II | Defined the research protocol and implemented the logical verifier and ProofWriter ingestion. Ran a 13-case preliminary Ollama pilot. [Initial report](reports/initial_phase_report.md) · [Phase II](reports/phase2_preliminary_report.md) |
| III–IV | Fit correctness monitors, tested regulation, and completed the two exact-model GPU adapter pilots. [Phase III](reports/phase3_execution.md) · [Phase IV](reports/phase4_execution.md) |
| V | Reproduced 432 exact-source candidate outputs, trained three adapter objectives, and evaluated calibration and action-value policies. [Phase V evidence](docs/research_protocol/phase5_development_results.md) |
| VI | Completed three seeded runs per objective, paired development assessment, policy replay, live and fault-handling rehearsals, and the historical leakage audit. [Phase VI evidence](docs/research_protocol/phase6_development_results.md) |
| VII–VIII | Developed the formal counterexample and philosophical synthesis. Compiled the manuscript and meeting materials, audited the figures and tables, and documented independent custody requirements. [Phase VII synthesis](reports/phase7_development_manuscript.md) · [Phase VIII record](reports/phase8_completion.md) |

## Main development results

On 144 shared theories, each adapted objective was run with three training seeds. All reviewers assessed the same fixed candidates for this comparison.

| Objective | Reasoning accuracy | Fixed-candidate review accuracy |
| --- | ---: | ---: |
| Frozen Qwen | 43.1% | 43.1% |
| Reasoning only | 61.3% | 60.0% |
| Review only | 57.4% | 75.0% |
| Joint | 66.0% | 53.2% |

The exploratory relative specialization effect was **+19.0 percentage points** with a crossed-bootstrap 95% interval of **+5.8 to +32.0**. In two seeds the joint model assigned Correct to every fixed candidate at the decision threshold. In the separate Phase V calibration analysis, binary correctness calibration improved Brier loss from **0.266 to 0.189** with the same AUROC. [Paired results](results/phase6/paired_development.json) · [Calibration results](results/phase5/monitors/metrics.json)

| Policy in the 96-case development replay | Correct | Optional padded input positions | Mean utility |
| --- | ---: | ---: | ---: |
| Direct answer | 53/96 | 0 | 0.104 |
| Score-free refit | 64/96 | 3,360 | 0.311 |
| Integrated review | 64/96 | 25,984 | 0.283 |
| Matched seeded repetition | 56/96 | 25,984 | 0.139 |
| Matched greedy repetition | 62/96 | 25,984 | 0.264 |
| Unconditional revision | 73/96 | 21,504 | 0.378 |

Integrated review and the score-free refit had the same observed accuracy. The score-free refit used fewer optional padded positions. Unconditional revision had the highest utility among the policies shown under the recorded cost schedule. The formal counterexample shows why a more accurate correctness forecast can yield lower decision value when it omits information about whether an intervention will help. [Replay and costs](results/phase6/regulation.json) · [Numerical audit](reports/phase8_numerical_audit.md)

The separate 76-case common-coverage rehearsals produced **26 vs 33 errors offline** and **27 vs 32 errors live** for integrated review versus matched repetition. Each arm used 95 optional forwards and 21,280 padded positions in both rehearsals. These comparisons establish development evidence and feasibility. [Rehearsal table](manuscript/tables/common-coverage-rehearsals.csv) · [Limitations](reports/phase8_limitations.md)

## Graphs

### Manuscript figures

**Training and specialization.** Seed-level accuracy by objective and exploratory paired contrasts. [Vector PDF](figures/phase8/training.pdf)

![Seed-level reasoning and fixed-candidate review accuracy beside paired contrast intervals](figures/phase8/training.png)

**Regulation.** Correct answers, optional padded positions and mean utility on the 96-case development replay. [Vector PDF](figures/phase8/regulation.pdf)

![Six development policies compared by correct answers, optional padded input positions and mean utility](figures/phase8/regulation.png)

### Monitor learning and calibration

| Phase | Learning curves | Reliability diagram |
| --- | --- | --- |
| III | ![Phase III correctness-monitor AUROC against number of training theories](results/phase3_monitors/learning_curves.png) | ![Phase III observed correctness against estimated correctness](results/phase3_monitors/reliability_diagram.png) |
| IV | ![Phase IV correctness-monitor AUROC against number of training theories](results/phase4/fresh_monitors/learning_curves.png) | ![Phase IV observed correctness against estimated correctness](results/phase4/fresh_monitors/reliability_diagram.png) |
| V | ![Phase V correctness-monitor AUROC against number of training theories](results/phase5/monitors/learning_curves.png) | ![Phase V observed correctness against estimated correctness](results/phase5/monitors/reliability_diagram.png) |

### Adapter training

| Phase IV QLoRA pilots | Phase V QLoRA development runs |
| --- | --- |
| ![Training and validation loss for the Phase IV FT01 and FT02 pilots](results/phase4/qlora_losses.png) | ![Training and validation loss for the Phase V reasoning-only, review-only and joint runs](results/phase5/qlora_losses.png) |

### Policy and rehearsal diagnostics

| Phase VI review reliability | Phase VI policy budgets |
| --- | --- |
| ![Observed correctness versus reviewer estimates on shared candidates](results/phase6/review_reliability.png) | ![Mean utility and coverage over optional padded input budgets](results/phase6/regulation_budget_curves.png) |

| Live rehearsal | Injected missing-output rehearsal |
| --- | --- |
| ![Error rates of integrated review and matched repetition on live eligible cases](results/phase6/closeout_live.png) | ![Error rates of integrated review and matched repetition with injected missing outputs](results/phase6/closeout_faults.png) |

## Requirements and reproduction

| Goal | What you need |
| --- | --- |
| Read results and inspect graphs | A Git checkout or the files linked above. The figures, aggregate results, and six CSV tables are tracked. |
| Run CPU software checks | Python 3.11 recommended, Git, and the project's development dependencies. The two real-data ingestion tests additionally need the upstream ProofWriter V2020.12.3 OWA development file. |
| Run the deterministic synthetic pilot | The CPU setup below. The pilot checks the training and evaluation pipeline using synthetic first-order outputs. |
| Rebuild the manuscript and graphs | Python, Matplotlib, Tectonic, and the tracked aggregate JSON files. GPU weights and raw datasets are unnecessary for this build. |
| Verify historical artifacts or reproduce GPU runs | Restore the archived development inputs, logs and checkpoints. Use an isolated CUDA environment and the exact pinned Qwen revision for the original GPU workflow. The nine seeded runs used an RTX 4050 Laptop GPU. Follow the recorded setup, hashes and launch arguments. [Training and provenance](docs/research_protocol/phase8_model_training.md) · [GPU setup](docs/research_protocol/local_gpu_commands.md) |

**CPU setup and pilot on PowerShell**

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check .
python -m compileall -q src scripts tests
$pilotOutput = Join-Path $env:TEMP ("iit-pilot-" + [guid]::NewGuid())
python -m scripts.run_pilot --output $pilotOutput
~~~

The complete workspace passed **41 tests**. A fresh public checkout without the upstream development file passed **39 tests** with **2 skipped**. The pilot command writes to a temporary directory so the archived pilot remains intact. [Reproducibility commands](docs/research_protocol/phase8_reproducibility.md)

**Rebuild the figures, tables and PDFs**

~~~powershell
python -m pip install matplotlib
python -m scripts.phase8_manuscript_assets
$build = Join-Path (Get-Location) 'output/pdf'
Push-Location manuscript
tectonic --outdir $build phase8_development_manuscript.tex
tectonic --outdir $build phase8_supervisor_presentation.tex
Pop-Location
~~~

Use the [reproducibility appendix](docs/research_protocol/phase8_reproducibility.md) for the full local leakage and artifact check commands. Restore the original Phase II ledgers under `results/phase2_ollama_pilot/` from the private archive before running the historical leakage audit or exact Phase III reconstruction. A new pilot cannot reproduce those original ledgers. The public branch includes the summaries. Commit IDs in run records refer to the original execution history. [Dataset policy](data/README.md)

## Research integrity and remaining work

- Development and calibration inputs are split by theory or design family where applicable. Labels, future evidence and evaluation proof traces stay outside inference. The historical verifier issue and its independently checked remediation are documented. [Leakage incident](docs/research_protocol/phase6_leakage_incident.md)
- Figures and tables describe pilots, development studies or rehearsals as labeled. The formal example establishes what is possible under explicit assumptions. Transfer to new reasoning environments and a general benefit from the integrated review policy remain open. [Limitations](reports/phase8_limitations.md)
- Confirmatory enrollment requires verified independent custody, a certified parent-template input adapter, and a bound manifest of 960 distinct-theory cases across at least 120 eligible families. The reserved partition remains sealed. [Frozen protocol](docs/research_protocol/phase6_confirmatory_protocol.md) · [Structural supplement](docs/research_protocol/phase6_structural_supplement_v1_1.md)
- The [public GitHub branch](https://github.com/namgaydw-tech/Computational-Metacognition-in-Artificial-Intelligence/tree/research/development) contains the approved publication history. The original history, 14 adapters, pinned base model, development ledgers and detailed run logs are preserved in the verified local backup.

## Repository guide

| Location | Contents |
| --- | --- |
| [src/](src/) · [scripts/](scripts/) · [tests/](tests/) | Implementation, experiment entry points and software tests |
| [configs/](configs/) · [data/](data/) | Pilot settings, dataset policy and local layout |
| [docs/](docs/) · [reports/](reports/) | Philosophy, mathematics, research protocols and phase reports |
| [results/](results/) · [figures/](figures/) | Archived metrics and plots |
| [manuscript/](manuscript/) · [output/pdf/](output/pdf/) | LaTeX, bibliography, appendices, CSV tables, manuscript and meeting PDFs |
