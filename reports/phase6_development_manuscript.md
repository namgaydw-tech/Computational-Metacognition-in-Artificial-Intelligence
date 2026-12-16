# Correctness assessment and intervention value in a computational reasoning system

The [Phase VII manuscript](phase7_development_manuscript.md) expands this draft. The Phase VI text remains the development-stage record from which it was developed.

**Development-stage manuscript · internal research draft**

Namgay D Wangchuk · IIT Kanpur, RISE Winter Research Internship

Supervisor · Prof. Lalit Saraswat

## Abstract

We ask whether a reasoning system can estimate the reliability of a candidate answer and use that estimate to choose a beneficial intervention. Across three seeds per training objective, reasoning and review showed relative specialization on the same 144 development theories. A controller with FT02 review and a controller without review each answered 64 of 96 structured trajectories correctly. The latter used substantially fewer optional padded input positions. Under a separate live rehearsal with matched coverage and optional forwards, the integrated policy made 27 errors and repeated reasoning made 32 across 76 cases, with a four-family paired exact test of (p=.125). These development results separate the success of candidate assessment from the utility of a regulation policy. The confirmatory reserve remains sealed.

## Theoretical account

First-order reasoning settles a claim. Monitoring uses evidence about the reliability of that process. Regulation chooses a subsequent operation. An external verifier can contribute evidence to this loop, act as a parallel reasoner, or directly substitute its own answer. Which explanation applies depends on realized causal organization and on the consequences of intervening on the signals available to the controller. More accurate probability of initial correctness cannot in general order the benefits of retrieval and revision. The same estimated probability may accompany recoverable and unrecoverable errors. [Argument and source analysis](../docs/philosophical_foundations/phase6_dissociation_and_attribution.md)

## Method

The system uses pinned Qwen2.5-1.5B-Instruct with NF4 inference, QLoRA adaptations, a review prompt on the frozen candidate, retrieval and a visible-evidence symbolic verifier. The action-value policy chooses among answer, retrieval, revision and abstention. Inference records and outcome targets stay separate. The nine seeded FT01-V2, FT02-V2 and FT03 replications each used 24 optimizer steps with the same training schedule and passed adapter reload checks. The confirmatory analysis and the development experiment ledger retain E01–E10's assigned roles. Paired seed-by-theory comparisons account for repeated measurements of the same cases. In regulation, optional forwards, padded shape, unpadded token consumption and latency remain separate measurements. [Development methods and metrics](../docs/research_protocol/phase6_development_results.md)

## Results

| Training objective | Reasoning | Fixed-candidate review |
| --- | ---: | ---: |
| Frozen base | 43.1% | 43.1% |
| Reasoning only | 61.3% | 60.0% |
| Review only | 57.4% | 75.0% |
| Joint | 66.0% | 53.2% |

The paired interaction was 19.0 percentage points with a 5.8–32.0 exploratory interval. The reasoning-only advantage over review-only on reasoning alone was imprecise. Two joint seeds labeled every candidate Correct at the fixed threshold despite ranking signal. Review-only performance weakened on its own model-produced answers. The design supports relative task specialization and leaves response priors, calibration and interference as competing explanations.

The integrated and score-free controllers both answered 64 of 96 correctly; the score-free policy used about one-eighth of the optional padded input positions. Matched seeded repetition answered 56 and unconditional revision answered 73. In the live rehearsal, the intact policy and repeated reasoning each used 95 optional forwards on 76 eligible cases. The integrated policy made five fewer errors, but it consumed more unpadded inputs and serial component latency. Missing-output injection preserved the denominator. These results support the method and a limited policy comparison under the measured conditions. They leave the incremental value of the monitoring signal unestablished. [Regulation and live rehearsal](phase6_closeout.md)

## Limitations and scope

The trajectories are constructed and cover few structurally independent families. Rehearsal reused the development family set. Exact graph differences are insufficient to establish independent samples. The work observes behavior under prompts and signal interventions, with limited access to the transformer mechanisms responsible for candidate assessment. It makes no claim of consciousness or introspective experience. A prospectively adopted family supplement defines conservative enrollment, but the restricted audit and sample enrollment remain pending custody. All estimates above are development results. [Custodian handoff](../docs/research_protocol/phase6_custodian_handoff_v1_1.md)
