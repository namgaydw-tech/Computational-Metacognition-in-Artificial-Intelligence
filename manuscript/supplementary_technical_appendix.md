# Supplementary technical appendix

The twelve original diagnostic figures document development experiments and rehearsals. The [Phase VIII manuscript](../output/pdf/phase8_development_manuscript.pdf) contains the two principal results figures. Select any image below to open the full-resolution original.

## Monitoring and calibration

The learning curves show how correctness discrimination changes as the number of training theories grows. Development AUROC measures how well the score ranks correct answers above incorrect ones. The reliability diagrams compare mean estimated correctness with observed correctness in each occupied probability bin. The diagonal indicates perfect bin-level calibration. Brier score measures squared probability error, so calibration can improve Brier score while leaving AUROC unchanged.

### Phase III · Early monitor pilot

| Learning curve | Reliability diagram |
| --- | --- |
| [![Development AUROC as a function of Phase III training theories](../results/phase3_monitors/learning_curves.png)](../results/phase3_monitors/learning_curves.png) | [![Estimated versus observed candidate correctness for Phase III monitors](../results/phase3_monitors/reliability_diagram.png)](../results/phase3_monitors/reliability_diagram.png) |
| Internal logistic and MLP discrimination remained near the low 0.60s across the plotted training sizes. The original sampling required verifier agreement on accepted ProofWriter rows, which helps explain the verifier-derived ceiling. | On 36 development cases, calibrating maximum class confidence lowered Brier score from 0.264 to 0.235. AUROC stayed at 0.617. Estimates from sparsely populated bins can vary substantially. |

[Phase III report](../reports/phase3_execution.md) · [Monitor aggregates](../results/phase3_monitors/metrics.json)

### Phase IV · Fresh-theory monitor transfer

| Learning curve | Reliability diagram |
| --- | --- |
| [![Development AUROC as a function of Phase IV training theories](../results/phase4/fresh_monitors/learning_curves.png)](../results/phase4/fresh_monitors/learning_curves.png) | [![Estimated versus observed candidate correctness for Phase IV monitors](../results/phase4/fresh_monitors/reliability_diagram.png)](../results/phase4/fresh_monitors/reliability_diagram.png) |
| At the full fresh training size, the internal logistic reached AUROC 0.809, matching raw confidence. The fresh MLP reached 0.786. The verifier-only and combined monitors reached 1.000 on the fully supplied cases. | On 36 development cases, recalibrating confidence lowered ECE from 0.234 to 0.082 using a separate 36-theory calibration partition. The full-context sample contained no observed verifier errors, so robustness to verifier failure remains open. |

[Phase IV report](../reports/phase4_execution.md) · [Monitor aggregates](../results/phase4/fresh_monitors/metrics.json)

### Phase V · Exact-source NF4 development cohort

| Learning curve | Reliability diagram |
| --- | --- |
| [![Development AUROC as a function of Phase V training theories](../results/phase5/monitors/learning_curves.png)](../results/phase5/monitors/learning_curves.png) | [![Estimated versus observed candidate correctness for Phase V monitors](../results/phase5/monitors/reliability_diagram.png)](../results/phase5/monitors/reliability_diagram.png) |
| At the largest fit size, internal logistic AUROC was 0.822 and the MLP reached 0.780. The paired interval for the logistic model's AUROC increment over calibrated confidence spanned zero. The evidence-derived verifier signals reached ceiling on the full-evidence cohort. | Calibration reduced Brier score from 0.266 to 0.189 on 144 development theories while AUROC stayed at 0.804. The internal logistic score reached Brier 0.169. These probability estimates concern current candidate correctness. |

[Phase V development results](../docs/research_protocol/phase5_development_results.md) · [Monitor aggregates](../results/phase5/monitors/metrics.json) · [Historical leakage and independent recomputation](../docs/research_protocol/phase6_leakage_incident.md)

## QLoRA training

### Phase IV · Four-step feasibility pilots

[![Token cross-entropy over optimizer steps for the FT01 and FT02 pilots](../results/phase4/qlora_losses.png)](../results/phase4/qlora_losses.png)

FT01 used reasoning supervision. FT02 used candidate review with a small amount of action supervision. Both ran four optimizer steps on the pinned Qwen model. Training points and validation markers report token cross-entropy. These pilots established feasible optimization and exact saved-adapter reload, with insufficient training and validation coverage for broader performance conclusions. [Phase IV execution record](../reports/phase4_execution.md) · [Pilot configuration](../configs/qlora_pilot.yaml)

### Phase V · Expanded objectives

[![Token cross-entropy over optimizer steps for FT01-V2, FT02-V2, and FT03](../results/phase5/qlora_losses.png)](../results/phase5/qlora_losses.png)

The expanded single-seed runs used reasoning-only FT01-V2, review-only FT02-V2, and joint FT03 supervision. Each reached the 24-step cap and validated at steps 8, 16, and 24. Targets differ across objectives, so the loss scales describe separate optimization runs and cannot substitute for the shared reasoning and review accuracy comparisons. Three seeded replications per objective were later scored in Phase VI. [Training details](../docs/research_protocol/phase5_development_results.md) · [Phase VI run registry](../results/phase6/run_registry.json)

## Regulation and controlled validation

### Phase VI · Development budget sweep

[![Mean utility and answer coverage across optional padded input limits](../results/phase6/regulation_budget_curves.png)](../results/phase6/regulation_budget_curves.png)

The panels display mean utility and coverage as the per-theory padded-input cap changes on the 96-case replay. At cap 448, the integrated and score-free refit both answered 64 cases correctly, with mean utilities of 0.283 and 0.311 under the recorded costs. Unconditional revision reached 73 correct and 0.378 utility. Padded input positions describe the recorded model input shape. Unpadded tokens, retrieval, verifier work, and latency differ independently. [Regulation results and cost comparators](../docs/research_protocol/phase6_development_results.md)

### Phase VI · Review reliability across seeds

[![Observed correctness versus predicted correctness on the fixed-candidate cohort](../results/phase6/review_reliability.png)](../results/phase6/review_reliability.png)

The plot pools review predictions by objective across the three seed blocks on the same frozen candidates. The review specialist reached mean Brier 0.176 and ECE 0.104, compared with 0.345 and 0.369 for the joint model. The joint model predicted Correct for every candidate at the fixed threshold in two of the three seeds. This plot describes current-candidate review on one cohort. Utility of retrieval or revision requires a separate outcome and cost evaluation. [Paired results](../results/phase6/paired_development.json) · [Evaluation design](../docs/research_protocol/phase6_development_results.md)

### Phase VI · Live rehearsal and missing outputs

| Live development rehearsal | Fault-injection rehearsal |
| --- | --- |
| [![Error rates for integrated review and matched repetition in the live rehearsal](../results/phase6/closeout_live.png)](../results/phase6/closeout_live.png) | [![Error rates with a deliberately missing terminal output in each arm](../results/phase6/closeout_faults.png)](../results/phase6/closeout_faults.png) |
| On the shared 76-case eligible mask, integrated review recorded 27 errors and matched repetition recorded 32. Both used 95 optional forwards and 21,280 padded positions. An exact sign-flip test over four development families gave p = 0.125. | The executor deliberately dropped one terminal output per arm after charging its computation. The same 76-case denominator yielded 28 and 33 errors, demonstrating the planned missing-output accounting in rehearsal. |

The separate offline common-coverage rehearsal recorded 26 and 33 errors. The live and fault plots cover distinct runs under their recorded conditions. Independent confirmatory evaluation remains pending. [Live aggregate](../results/phase6/closeout_live.json) · [Fault aggregate](../results/phase6/closeout_faults.json) · [Rehearsal protocol and verification](../reports/phase6_closeout_technical_appendix.md)
