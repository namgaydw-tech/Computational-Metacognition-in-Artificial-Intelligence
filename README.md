# Computational Metacognition in Artificial Intelligence

**Integrating Philosophical Theories of Cognition with Empirical Reasoning Systems**

Namgay D Wangchuk · Supervisor Prof. Lalit Saraswat

IIT Kanpur · RISE Winter Research Internship 2026

**Research status** · `Phases I–VIII complete as a development package` · `Independent confirmatory evaluation pending`

[Manuscript PDF](output/pdf/phase8_development_manuscript.pdf) · [Manuscript source](manuscript/phase8_development_manuscript.tex) · [Supervisor presentation](output/pdf/phase8_supervisor_presentation.pdf) · [Completion report](reports/phase8_completion.md)

## Contents

- [Research overview and motivation](#research-overview-and-motivation)
- [Philosophical foundations](#philosophical-foundations)
- [Mathematical framework](#mathematical-framework)
- [Architecture](#architecture)
- [Data and model training](#data-and-model-training)
- [Experiments E01–E10](#experiments-e01e10)
- [Experimental results](#experimental-results)
- [Monitoring, regulation and limitations](#monitoring-regulation-and-limitations)
- [Supplementary graph gallery](#supplementary-graph-gallery)
- [Repository structure](#repository-structure)
- [Installation and reproduction](#installation-and-reproduction)
- [Research progress and confirmatory status](#research-progress-and-confirmatory-status)
- [Documentation, citation and research use](#documentation-citation-and-research-use)

## Research overview and motivation

When a reasoning system suspects an answer is wrong, can it tell whether to retrieve evidence, revise the answer or stop? A score that forecasts current correctness may carry little information about which intervention will help. This project tests that distinction using constrained logical reasoning, a pinned language model, an evidence-based symbolic verifier, and a controller with explicit costs.

The development study contributes a controlled way to assess **reasoning accuracy, correctness assessment, and the value of regulating subsequent actions**. It combines an exact counterexample, three-seed QLoRA comparisons, and replay tests against matched repetition, score-free regulation, and unconditional revision. The results show why gains on review accuracy and changes in controller behavior need to be evaluated separately from net policy benefit.

## Philosophical foundations

| Perspective | Connection to the implemented system |
| --- | --- |
| Tim van Gelder | The dynamical hypothesis motivates tracking how evidence changes after retrieval and how actions alter the next reasoning state. The controller implements a budgeted sequence of transitions. |
| Gualtiero Piccinini | A mechanistic account motivates describing the reasoner, reviewer, verifier and controller by their operations and interfaces. Each can be studied by removing a component or changing its inputs. |
| David Chalmers | Causal organization motivates distinguishing the production of an assessment score from the role that score plays in downstream action selection. The score intervention tests that functional role. |
| Zenon Pylyshyn | Functional architecture motivates distinguishing what the system computes from how its components realize the computation. The analysis describes observable signals and decisions at the system boundary. |
| John Flavell | Monitoring one’s own cognitive activity motivates testing whether a reviewer can assess candidates produced by its own model as well as a shared candidate source. |
| Thomas O. Nelson and Louis Narens | Their object-level and meta-level distinction motivates separate tests of upward monitoring and downward control. The distinction predates this project. |

A verifier that replaces a label performs **external error correction**. An evidence-based verifier can also contribute to a monitoring loop when a controller uses its output to direct further work. Assigning a correctness score to a fixed candidate demonstrates **correctness assessment**. The project tests functional behavior of the composite system and leaves subjective awareness and privileged access to internal reasoning unresolved. [Argument matrix](docs/philosophical_foundations/phase8_argument_matrix.md) · [Verified bibliography](manuscript/bibliographic_verification.md)

## Mathematical framework

Let $Y_0$ indicate correctness of the first answer, $I$ denote available information, $Y_a$ indicate the outcome after action $a$, and $K_a$ denote its cost. The monitor forecasts $Y_0$. The controller chooses a feasible action by its expected utility.

$$
p(I) = \Pr(Y_0 = 1 \mid I)
$$

$$
v(I,a) = \mathbb{E}\!\left[R(Y_a,a)-K_a \mid I\right]
$$

In the counterexample, two equally likely states both have initial correctness $0.60$. Retrieval increases correctness to $0.90$ in the first state and leaves it at $0.60$ in the second. Retrieval costs $0.10$. A correct answer earns one unit, and an incorrect answer earns zero.

| Forecast available to the policy | Expected Brier loss | Best attainable policy | Expected utility |
| --- | ---: | --- | ---: |
| 0.60 in both states | 0.2400 | Retrieve in both | 0.65 |
| 0.59 in the first state and 0.61 in the second | 0.2401 | Retrieve only in the first | 0.70 |

The second forecast has slightly worse Brier loss and reveals which state the controller is in. The extra information lets the controller avoid an intervention that costs more than it adds. This is an exact example under the stated assumptions. [Proof and sufficient-observation result](manuscript/mathematical_appendix.tex) · [Formal notes](docs/mathematical_framework/phase7_monitoring_and_action_value.md)

## Architecture

~~~mermaid
flowchart TD
    Q["Question and visible evidence"] --> R["Frozen Qwen reasoner or QLoRA variant"]
    C["BM25 corpus"] --> B["BM25 retrieval"]
    R --> H["Candidate answer and class probabilities"]
    Q --> V["Independent symbolic verifier"]
    H --> M["Metacognitive monitoring"]
    V --> M
    H --> P["Confidence calibration"]
    M --> A["Adaptive regulation controller"]
    P --> A
    A --> AN["ANSWER"]
    A --> AB["ABSTAIN"]
    A --> RE["RETRIEVE"]
    A --> RV["REVISE"]
    RE --> B
    B -->|"New evidence within budget"| Q
    RV -->|"Another reasoner pass within budget"| R
~~~

The original framework (`E01–E06`) covers the frozen reasoner, baseline comparisons, verifier, retrieval and threshold control. The learned extensions (`E07–E10`) add trained correctness estimators, action-value regulation, QLoRA and integration of the learned reviewer. Class confidence is the model’s probability for a predicted class. A calibrated correctness estimate forecasts whether the candidate is right. UNKNOWN is a task label. ABSTAIN is a controller decision. [Architecture and information boundaries](docs/architecture/system.md)

## Data and model training

The development data combine **ProofWriter V2020.12.3 open-world entailment** and authored logical trajectories. The exact NF4 collection contains 432 distinct theory IDs, with 144 each for training, calibration and development. Generated trajectories are partitioned by rule family before selecting lexical examples. The regulation study uses 144 fit trajectories and 96 evaluation trajectories. Inference, evidence verification and scoring have separate input contracts. The pinned acquisition and hash instructions are in the [dataset audit](docs/research_protocol/proofwriter_audit.md) and [data policy](data/README.md).

~~~mermaid
flowchart LR
    D["Development inputs and provenance"] --> S["Partition whole theories or template families"]
    S --> T["Train"]
    S --> K["Calibrate"]
    S --> E["Evaluate development"]
    E --> G["Aggregate tables and graphs"]
    X["Sealed confirmatory source"] --> Z["Independent custody and adapter gate"]
~~~

The exact baseline is **Qwen2.5-1.5B-Instruct** at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The checkpoint SHA-256 is recorded in the [model and training provenance](docs/research_protocol/phase8_model_training.md). QLoRA freezes the quantized base and trains low-rank adapters. Phase VI used NF4 with bfloat16 compute on an NVIDIA GeForce RTX 4050 Laptop GPU. The historical Ollama Q4_K_M pilot is a separate contingency configuration.

| Stage | Trained adapters | Configuration |
| --- | ---: | --- |
| Phase IV feasibility | 2 | FT01 reasoning and FT02 correctness review, four steps each |
| Phase V development | 3 | FT01-V2 reasoning, FT02-V2 review and FT03 joint training, 24 steps per run |
| Phase VI controlled replication | 9 | Three starts per Phase V objective, seeds `20261218`, `20261219` and `20261220`, 24 steps per run |

The Phase VI launcher uses a maximum sequence length of 768, gradient accumulation of 4, and validation every 8 steps. The nine adapters passed exact tensor checks after reload. The exact-collection reproduction agreed on all **432 candidate predictions** and their maximum label probabilities. [Training launcher](scripts/run_phase6_replication.ps1) · [Model registry](results/phase6/run_registry.json) · [Prediction reproduction](results/phase6/phase5_reproduction.json)

## Experiments E01–E10

| ID | Configuration | Development comparison |
| --- | --- | --- |
| E01 | Direct reasoning | Frozen Qwen baseline |
| E02 | Self-critique | Revision of fixed initial answers, including harmful changes |
| E03 | Repeated sampling | Repeated reasoning, including matched optional forwards and padded input shape in Phase VI |
| E04 | External verifier | Evidence-derived verification and the visible-verifier-only policy |
| E05 | Original full framework | Threshold-based monitoring and regulation |
| E06 | Ablations | Remove or perturb the monitoring score |
| E07 | Learned monitoring | Fit and evaluate correctness estimates with discrimination and calibration metrics |
| E08 | Learned regulation | Compare simulated-state control with trajectory-trained action values |
| E09 | QLoRA adaptation | Compare reasoning-only, review-only and joint objectives across seeds |
| E10 | Integrated policy | Evaluate the fitted controller with FT02-V2 review under recorded costs |

[Experiment registry](experiments/README.md) · [Phase VI comparisons and preserved configurations](docs/research_protocol/phase6_development_results.md#e01e10-continuity)

## Experimental results

All values below are **development-stage evidence**. Across 144 shared theories, each adapted objective was run with three training seeds. The fixed-candidate comparison supplies every reviewer with the same candidates.

| Training objective | Reasoning accuracy | Fixed-candidate review accuracy |
| --- | ---: | ---: |
| Frozen Qwen | 43.1% | 43.1% |
| Reasoning only | 61.3% | 60.0% |
| Review only | 57.4% | 75.0% |
| Joint training | 66.0% | 53.2% |

The exploratory relative specialization effect was **+19.0 percentage points**, with a crossed-bootstrap 95% interval of **+5.8 to +32.0**. In two seeds the joint model rated every fixed candidate Correct at the decision threshold despite retaining ranking signal. In the separate Phase V calibration analysis, Brier loss fell from **0.266 to 0.189** with unchanged AUROC. [Paired analysis](results/phase6/paired_development.json) · [Calibration results](results/phase5/monitors/metrics.json)

[![Phase VIII training figure showing seed-level accuracies and exploratory paired contrasts](figures/phase8/training.png)](figures/phase8/training.png)

*Figure 1. Fixed-candidate review is strongest for the review-only objective. The scatter shows seed variability, including the joint objective’s unstable review accuracy. The contrast intervals are exploratory.* [Vector PDF](figures/phase8/training.pdf)

| Policy on 96 development trajectories | Correct | Optional padded input positions | Mean utility |
| --- | ---: | ---: | ---: |
| Direct | 53/96 | 0 | 0.104 |
| Score-free refit | 64/96 | 3,360 | 0.311 |
| Integrated review | 64/96 | 25,984 | 0.283 |
| Matched seeded repetition | 56/96 | 25,984 | 0.139 |
| Matched greedy repetition | 62/96 | 25,984 | 0.264 |
| Unconditional revision | 73/96 | 21,504 | 0.378 |

[![Phase VIII regulation figure comparing policy accuracy, optional padded positions and mean utility](figures/phase8/regulation.png)](figures/phase8/regulation.png)

*Figure 2. Integrated and score-free policies answered 64/96 correctly at different optional padded input counts. Unconditional revision delivered the highest observed accuracy and utility among the plotted policies under the primary cost schedule.* [Vector PDF](figures/phase8/regulation.pdf)

## Monitoring, regulation and limitations

Replacing the review score with a constant changed 14 decisions while leaving accuracy at 64/96. The score affected the controller, but the score-free refit achieved the same observed accuracy at lower optional padded input usage and higher utility. An early threshold or simulated controller answered 20/96 correctly in each case with 50% coverage. Retrieval helped some cases and degraded others when the available document was misleading.

In matched replay and rehearsal, optional case-level forwards and padded input shape capture specified resource dimensions. Actual unpadded inputs, verifier work, retrieval, and latency can differ. The 76-case common-coverage rehearsals gave **26 vs 33 errors offline** and **27 vs 32 live**, with 95 optional forwards and 21,280 padded positions per arm. The live and replay results are distinct and use development cases. [Regulation record](results/phase6/regulation.json) · [Rehearsal table](manuscript/tables/common-coverage-rehearsals.csv)

The experiments use a fixed model family, constructed task distributions, limited development families and explicitly chosen costs. Own-candidate assessment may change the case distribution and baseline error prevalence. Calibration, ranking and useful action selection answer different questions. [Numerical audit](reports/phase8_numerical_audit.md) · [Limitations](reports/phase8_limitations.md)

## Supplementary graph gallery

Select any plot to open the original at full resolution. AUROC measures how well a score ranks correct candidates above incorrect ones on the development cohort. Learning curves plot this measure across training sizes. A reliability diagram compares estimated correctness with the observed proportion correct in score bins. Verifier-based curves can benefit from strong visible logical evidence on selected cases. They support a claim about available evidence and the verifier on those cohorts. Broader transfer and privileged internal access remain open.

<details>
<summary><strong>Phases III–V · Monitor learning curves and reliability</strong></summary>

| Phase | Development AUROC by training size | Correctness reliability |
| --- | --- | --- |
| III | [![Phase III correctness-monitor AUROC across training-set sizes](results/phase3_monitors/learning_curves.png)](results/phase3_monitors/learning_curves.png) | [![Phase III estimated correctness compared with observed correctness](results/phase3_monitors/reliability_diagram.png)](results/phase3_monitors/reliability_diagram.png) |
| IV | [![Phase IV fresh-cohort correctness-monitor AUROC across training-set sizes](results/phase4/fresh_monitors/learning_curves.png)](results/phase4/fresh_monitors/learning_curves.png) | [![Phase IV fresh-cohort reliability of correctness estimates](results/phase4/fresh_monitors/reliability_diagram.png)](results/phase4/fresh_monitors/reliability_diagram.png) |
| V | [![Phase V exact-source correctness-monitor AUROC across training-set sizes](results/phase5/monitors/learning_curves.png)](results/phase5/monitors/learning_curves.png) | [![Phase V reliability of correctness estimates from the exact-source cohort](results/phase5/monitors/reliability_diagram.png)](results/phase5/monitors/reliability_diagram.png) |

**Phase III** uses a preliminary cohort and confidence calibration lowered Brier loss from 0.264 to 0.235. **Phase IV** uses a fresh cohort selected without verifier filtering. Its verifier-only and combined monitors reached AUROC 1.000 with fully supplied evidence. **Phase V** uses the exact-source NF4 collection and separates discrimination from calibration. The historical verifier-field remediation is documented in the [leakage audit](docs/research_protocol/phase6_leakage_incident.md).

</details>

<details>
<summary><strong>Phases IV–V · QLoRA training diagnostics</strong></summary>

[![Phase IV training and validation loss for FT01 reasoning and FT02 review pilots](results/phase4/qlora_losses.png)](results/phase4/qlora_losses.png)

**Phase IV.** The four-step pilots check feasibility of real backward passes, adapter saves, and reloads for reasoning and review. They provide short-run training evidence.

[![Phase V training and validation loss for reasoning-only, review-only and joint QLoRA objectives](results/phase5/qlora_losses.png)](results/phase5/qlora_losses.png)

**Phase V.** The expanded runs compare loss trajectories for reasoning, correctness review, and joint supervision over 24 steps. Loss curves diagnose training. The paired task metrics measure the resulting behavior.

</details>

<details>
<summary><strong>Phase VI · Budgets, review reliability and live rehearsal</strong></summary>

[![Phase VI development utility and coverage across optional input budgets](results/phase6/regulation_budget_curves.png)](results/phase6/regulation_budget_curves.png)

**Budget sweep.** Mean utility and coverage show how the development policies respond to increasing optional padded input caps. Retrieval, verifier and latency costs remain separate in the run records.

[![Phase VI reliability diagram for fixed-candidate correctness review](results/phase6/review_reliability.png)](results/phase6/review_reliability.png)

**Review reliability.** Estimated correctness is compared with the observed correctness frequency on shared frozen candidates. This complements threshold accuracy and AUROC for the joint and specialist models.

| Live rehearsal | Injected missing-output rehearsal |
| --- | --- |
| [![Phase VI live error rates for integrated review and matched repetition](results/phase6/closeout_live.png)](results/phase6/closeout_live.png) | [![Phase VI error rates for both arms with missing-output faults injected](results/phase6/closeout_faults.png)](results/phase6/closeout_faults.png) |
| **Live.** Both policies were executed on the shared eligibility mask. The run tests live execution and matched resource accounting. | **Missing outputs.** With a deliberate missing optional output in each arm, failures counted as errors under the fixed denominator. This tests failure accounting on development cases. |

[Live run](results/phase6/closeout_live.json) · [Fault run](results/phase6/closeout_faults.json)

</details>

All figures use the original tracked image files. The [supplementary technical appendix](manuscript/supplementary_technical_appendix.md) presents the 12 diagnostic figures separately. The [manuscript](output/pdf/phase8_development_manuscript.pdf) includes the two principal findings as vector figures.

## Repository structure

| Path | Contents |
| --- | --- |
| [src/](src/) · [scripts/](scripts/) · [tests/](tests/) | Implementation, experiment entry points and validation |
| [configs/](configs/) · [experiments/](experiments/) · [data/](data/) | Pilot settings, experiment registry and dataset procedures |
| [docs/](docs/) · [reports/](reports/) | Philosophy, mathematics, research protocols, results, and progress reports |
| [results/](results/) · [figures/](figures/) | Archived metrics and figures |
| [manuscript/](manuscript/) · [output/pdf/](output/pdf/) | Editable LaTeX, bibliography, six CSV tables, supplement and PDFs |

## Installation and reproduction

### CPU setup and software validation

Python 3.11 is recommended for the documented setup. The package declares Python 3.10–3.12 in [pyproject.toml](pyproject.toml). From the repository root in PowerShell:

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

The complete workspace passed **41 tests**. A public checkout without the upstream development file previously passed 39, with 2 real-data tests skipped. The synthetic pilot writes to a separate temporary directory and exercises training and evaluation plumbing.

### Model inference, training and evaluation

For a model-load smoke test, first configure the compatible CUDA PyTorch stack, verify the device, and restore the checksum-verified model snapshot to the local cache. Follow the [GPU setup](docs/research_protocol/local_gpu_commands.md) and [model provenance](docs/research_protocol/phase8_model_training.md). This smoke test is separate from the historical training workflow.

~~~powershell
python -m scripts.run_qwen_smoke --model data/cache/models/Qwen2.5-1.5B-Instruct --device cuda
~~~

For the stored Phase VI reproduction, restore the original development inputs and checkpoints to the documented paths, and use the archived launcher. The workflow expects PowerShell 7, the `.venv-gpu` interpreter, verified base weights, and the Phase V reference data and summaries. The launcher skips completed runs.

~~~powershell
$env:PYTHONPATH = 'src'
pwsh -NoProfile -File scripts/run_phase6_replication.ps1
.\.venv-gpu\Scripts\python.exe -m scripts.phase6_score 20261218
python -m scripts.phase6_verify --require-all
~~~

The scoring command above covers one seed. For the full seed loop, trajectory generation and offline replay, use the [Phase VI execution record](docs/research_protocol/phase6_execution_state.md). The [reproducibility appendix](docs/research_protocol/phase8_reproducibility.md) lists the exact historical artifact and leakage checks. Restore the original Phase II ledgers under `results/phase2_ollama_pilot/` from the private research archive for the historical leakage audit or exact Phase III reconstruction. A new pilot cannot reproduce those ledgers. GitHub contains the aggregate records. Commit IDs in run records identify the original execution history.

### Rebuild the figures, tables and PDFs

~~~powershell
python -m pip install matplotlib
python -m scripts.phase8_manuscript_assets
$build = Join-Path (Get-Location) 'output/pdf'
Push-Location manuscript
tectonic --outdir $build phase8_development_manuscript.tex
tectonic --outdir $build phase8_supervisor_presentation.tex
Pop-Location
~~~

The manuscript builder uses the tracked aggregate records. The original development package checked the 14 adapter hashes, pinned base checkpoint, frozen protocol hashes, archived numbers and rendered PDFs. The historical verifier issue and evidence-based reconstruction are documented in the [leakage incident record](docs/research_protocol/phase6_leakage_incident.md).

## Research progress and confirmatory status

| Phase | Completed development work |
| --- | --- |
| I | Research design, logic engine and evaluation scaffold. [Initial report](reports/initial_phase_report.md) |
| II | ProofWriter ingestion and preliminary local inference. [Phase II report](reports/phase2_preliminary_report.md) |
| III | Monitor fitting, controlled replay and recovery. [Phase III report](reports/phase3_execution.md) |
| IV | Fresh development cohort and first two GPU adapter pilots. [Phase IV report](reports/phase4_execution.md) |
| V | Exact-source collection, three QLoRA objectives and learned action values. [Development results](docs/research_protocol/phase5_development_results.md) |
| VI | Seeded replication, leakage remediation, regulation and evaluation rehearsal. [Closeout](reports/phase6_closeout.md) |
| VII | Formal and philosophical synthesis, draft and supervisor materials. [Development manuscript](reports/phase7_development_manuscript.md) |
| VIII | Manuscript and technical supplement, verified tables and figures, and custody handoff. [Completion report](reports/phase8_completion.md) |

The confirmatory partition remains sealed. Enrollment requires verified independent custody, a certified parent-template input adapter, and a frozen manifest with 960 distinct-theory cases across at least 120 eligible families. Gold labels, evaluation proofs, and future evidence stay outside inference. The manuscript is a development-stage research draft awaiting independent confirmation. [Frozen confirmatory protocol](docs/research_protocol/phase6_confirmatory_protocol.md) · [Structural supplement](docs/research_protocol/phase6_structural_supplement_v1_1.md) · [Custodian handoff](docs/research_protocol/phase8_independent_custodian_handoff.md)

## Documentation, citation and research use

- [Full manuscript package](manuscript/README.md) · [Mathematical appendix](manuscript/mathematical_appendix.tex) · [Supplementary technical appendix](manuscript/supplementary_technical_appendix.md)
- [Experimental tables](manuscript/tables/) · [Numerical claim audit](reports/phase8_numerical_audit.md) · [Bibliography and source verification](manuscript/bibliographic_verification.md)
- [Research limitations](reports/phase8_limitations.md) · [Reproducibility appendix](docs/research_protocol/phase8_reproducibility.md) · [Supervisor discussion guide](reports/phase8_supervisor_discussion_2026-12-18.md)

**Provisional citation**

~~~bibtex
@unpublished{wangchuk2026computationalmetacognition,
  author = {Wangchuk, Namgay D},
  title  = {Computational Metacognition in Artificial Intelligence:
            Integrating Philosophical Theories of Cognition with Empirical Reasoning Systems},
  year   = {2026},
  note   = {Development-stage draft, IIT Kanpur RISE Winter Research Internship}
}
~~~

Namgay D Wangchuk is the researcher and draft author. Prof. Lalit Saraswat is the research supervisor. The project uses the contributions of van Gelder, Piccinini, Chalmers, Pylyshyn, Flavell, and Nelson and Narens as discussed in the [verified references](manuscript/bibliographic_verification.md). The model and dataset sources are attributed in the [provenance record](docs/research_protocol/phase8_model_training.md).

**Licensing.** The repository has no top-level license. Repository licensing remains to be decided. Upstream software, model weights, papers and datasets carry their own terms. Keep the privately archived pilot ledgers and development run records out of the public release. Follow the [dataset policy](data/README.md) for acquisition and redistribution.
