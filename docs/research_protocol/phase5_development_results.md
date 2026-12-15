# Phase V development results

**Status** · Single-seed exploratory experiments on training, calibration and development data. The confirmatory partition remains sealed. The GPU was an RTX 4050 Laptop with driver 617.48. All Phase V SLM runs used the official Qwen2.5-1.5B-Instruct checkpoint at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` loaded in NF4 with bfloat16 compute. Phase IV Ollama Q4_K_M results are a separate backend and cohort.

## Phase IV reproduction

The replay of the Phase IV candidate and critique audit was semantically identical to the committed `results/phase4/analysis.json`, including source hashes, complete audit status, metrics and intervals. The RTX separately reloaded both saved Phase IV adapters and reproduced their top probe tokens, 4049 and 40468. Their checked-in summaries record their original 224 updated tensors each and zero save/reload probe drift. The original final-adapter bytes matched both recorded SHA-256 hashes and the original summaries matched their checked-in copies. The independent recheck of the historical probes used the stored top token because the historical aggregate did not retain the full logit vector. The published four-step training events were preserved without rerunning those pilot optimizations.

## Candidate cohort and integrity

There were 432 successful predictions from 432 previously unused theory IDs and normalized contexts. The 360 ProofWriter cases included depths 0, 1, 2, 3 and 5. The 72 generated cases use the inherited synthetic grammar with different theory IDs. That stratum tests new theory instances within a shared generator. Each of train, calibration and development contains 144 theories and 48 examples per logical label. Correct candidate counts were 65, 61 and 62 respectively. Training included 79 observed errors, of which 17 had maximum label score at least 0.8. Selection preceded model scoring and was balanced by the dataset reference label within source strata, without filtering on verifier agreement. Consequently accuracy and calibration describe this balanced cohort.

The original legacy collection packet stored a synthetic verifier annotation copied from the synthetic reference label. The first-order model received only the prompt string. During recovery all 432 prompts were compared against the sanitized packets, the synthetic verifier was recomputed from its own facts and rules, and the monitor was rerun on independently computed verifier outputs. The sanitized packet has neither verifier nor gold fields. All verified evidence values agreed with the respective gold targets after independent recomputation. This explains a verifier ceiling on the full-evidence task and limits what its results say about real evidence gaps.

Inference used constrained first-token normalization over three label tokens. Agreement used two seeded draws at temperature 0.7 from that same categorical distribution. This is a feature of the output distribution. The collection took 23.9 seconds after model load and peaked at 1.29 GiB allocated. Local packet, candidate, label and training hashes are in [collection](../../results/phase5/collection.json) and the [data audit](../../results/phase5/training_manifest.json).

## E09 expanded adapter training

All adapters used LoRA rank 8, alpha 16, 2,179,072 trainable parameters, effective batch size four, maximum length 768 and AdamW at an initial learning rate of 0.0002. Validation used 24 development records at steps 8, 16 and 24 with patience two. All three ran to the 24-step cap. The best development checkpoint was exported. The three final adapters independently reloaded with exact saved tensors and zero probe logit drift. The 24-step cap processes 96 allocations from each training dataset. This single-seed budget covers only part of one epoch in each run. FT03 went ahead after the separate objectives improved on their respective base comparisons. It alternates 158 reasoning and 158 review training records from their training pools.

The recorded 20261208 seed controls the Trainer. The historical runs initialized LoRA before Trainer seeding, so reruns need an explicit initialization seed to target byte-identical weights. The completed artifacts and their hashes capture the trained states from this execution.

The GPU logs included a Triton FLOP-counter warning and a bitsandbytes deprecation warning. Deterministic generation ignored sampling flags in the checkpoint generation configuration. The execution state links the local logs. Model-call timing and allocated CUDA bytes are the more direct efficiency evidence for these runs.

| Run | Training rows | Selected step | Training loss | Selected val. loss | Processed input tokens | Peak allocated GiB | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FT01-V2 | 306 | 16 | 0.480 | 0.525 | 15,552 | 2.45 | 112.8 |
| FT02-V2 | 158 | 24 | 0.563 | 0.185 | 18,650 | 2.54 | 104.3 |
| FT03 | 316 | 24 | 0.635 | 0.232 | 17,740 | 2.53 | 86.2 |

| Run | Reasoning constrained /144 | Reasoning generation /12 (unparsed) | Review constrained /144 | Review generation /12 (unparsed) |
| --- | ---: | ---: | ---: | ---: |
| FT00 | 62 | 4 (7) | 62 | 6 (1) |
| FT01-V2 | 103 | 9 (0) | 83 | 6 (0) |
| FT02-V2 | 85 | 7 (0) | 107 | 7 (0) |
| FT03 | 100 | 9 (0) | 108 | 8 (0) |

FT01-V2's gain persists under a shared label-scoring protocol where parsing cannot account for it. Its score measures held-out label decisions and leaves the validity of model-produced reasoning traces open. FT02-V2 and FT03 judged identical frozen candidates and saw the same evidence across variants. FT01-V2 predicted “Incorrect” 143 times for 83 correct judgments, only one more than the all-Incorrect baseline of 82. The joint pilot approached the specialist reasoning result and matched the specialist review result closely. A gain of one review case and a difference of three reasoning cases are too small to establish synergy or interference in a single-seed development comparison. FT02 supervised correctness, evidence sufficiency and the target label. Abstention was introduced by the separate decision policy. [E09 aggregate](../../results/phase5/adapters.json) · [Training curves](../../results/phase5/qlora_losses.png)

The separate 36-case three-field generation audit used 12 cases per first-order logical label. FT02-V2 parsed all 36, judged 24 correctly, reported sufficiency correctly 18 times and gave the correct outcome label 16 times. It repaired 11 of 22 wrong initial candidates. FT03 also parsed all 36, judged 25 correctly, reported sufficiency correctly 21 times and gave the correct outcome label 17 times. It repaired 8 of 22 initial mistakes. FT00 never satisfied the full three-field grammar, which limits semantic comparisons with the base in this test. The constrained binary review comparison above avoids this format dependence. [Review-field audit](../../results/phase5/review_fields.json)

## E07 correctness discrimination and calibration

| Monitor | AUROC | AUPRC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: |
| Maximum class score | .804 | .800 | .266 | .295 |
| Temperature-scaled class score | .806 | .794 | .197 | .162 |
| Logistic-calibrated maximum | .804 | .800 | .189 | .151 |
| Internal logistic | .822 | .805 | .169 | .104 |
| Internal MLP | .780 | .743 | .190 | .103 |
| Verifier-only | 1.000 | 1.000 | .001 | .025 |
| Combined | 1.000 | 1.000 | .001 | .023 |

Temperature 2.591 reduced multiclass NLL on the calibration partition from 1.146 to .970. MC02 improved correctness estimation on independent development theories. The paired bootstrap 95% interval for its Brier change versus MC01 was [−.118, −.034], with identical AUROC. MC03 improved Brier versus MC02 [−.035, −.005], while its AUROC change [−.014, +.059] leaves incremental discrimination unresolved. The MLP hit its iteration limit and failed to show a discrimination advantage. The verifier-derived outputs were at ceiling on full evidence. No hidden-state probe was run. [Risk–coverage points, intervals and sample-size sweeps](../../results/phase5/monitors/metrics.json) · [Reliability diagrams](../../results/phase5/monitors/reliability_diagram.png) · [Theory learning curves](../../results/phase5/monitors/learning_curves.png)

## E08 and E10 regulation and interventions

Each ridge model estimates action-specific correctness, incremental prompt tokens and amortized model latency. The score uses +1 for a correct answer, −1 for an error and −.30 for abstention in the primary setting. Retrieval and revision carry fixed costs .08 and .12 plus .0001 per optional input token and .005 per amortized second. Sensitivity settings drop retrieval cost to .02 or reduce abstention penalty to .15, increasing the relative penalty of an incorrect answer. Costs were specified in the implementation before inspecting the new template-held-out replay. The original simulated controller and calibration model are transported from the Q4_K_M development setup.

The Phase IV 16-train/8-development trajectory replay gave utility .500 to direct answering and to the action-value policy, .458 to retrieval-first, and −.192 to both original controllers. Its costly unconditional revision had utility −.630. The new NF4 pilot has 48 training and 24 development trajectories, with eight training templates and four development templates. Development used longer chains and reversed rule wording. For each state the evaluator ran actual direct, retrieved, revised and a second direct reasoning call where applicable. The controller saw only current confidence or review score, observable visible-evidence features and the visible verifier output. Outcomes from alternative actions and hidden targets were used for fitting and scoring. Availability of visible support is explicit in this constructed benchmark, which gives retrieval-first a strong observable cue.

| Policy | Correct /24 | Coverage | Primary utility | Optional input tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct | 15 | 100% | .250 | 0 |
| Original fixed and simulated | 9 each | 50% | .056 | 836 |
| Retrieval-first | 20 | 100% | .623 | 836 |
| Confidence-only gate | 1 | 12.5% | −.304 | 0 |
| Visible verifier label | 16 | 100% | .333 | 0 |
| Unconditional revision | 15 | 100% | .119 | 2,504 |
| One generic extra forward | 16 | 100% | .323 | 2,528 |
| Action-value | 18 | 95.8% | .497 | 627 |
| Integrated FT02-V2 | 18 | 95.8% | .484 | 3,611 |

Retrieval-first had risk 4/24 and the action-value and integrated policies had risk 5/23 among answered cases. Retrieval-first beat them under all three cost settings. The exploratory four-template bootstrap interval for action-value minus retrieval-first utility spans [−.467, +.087]. The old controllers' 12 abstentions depressed total accuracy. Retrieval-first recovered all five available corrections. The learned policy captured three. Eight development retrievals hit known relevant evidence and all eight produced correct terminal labels. With no relevant document, the search left the original answer in place. Unconditional revision fixed one error and introduced one. Four candidate changes diverged from the visible verifier, including revisions of unsupported claims. The induced three Phase IV errors reproduced on the prior replay, with zero corrections from its internal revision gate.

Keeping FT02 computation charged, constant and inverted scores changed one action each and produced the same 18 correct answers. Shuffling changed no actions across 128 permutations in the primary setup. The refit without any confidence dimension matched the confidence-based action-value choices. The intact FT02 monitor cost 2,984 more optional input tokens than that removal control. On this pilot its score ranked direct correctness at AUROC .526, versus .541 for maximum confidence. Low FT02 review scored retrieval corrections at .453 AUROC on five events, versus .505 for low confidence. Revision-benefit ranking has only one event. The intervention shows some causal sensitivity and no reproducible utility gain over relevant controls. The generic extra-forward diagnostic caps the extra reasoning call per case. It differs from the integrated pipeline in number of calls and optional tokens, and differs from the original E03 stochastic repetition protocol. Latencies are batch-amortized model timings. They exclude retrieval-index construction and system orchestration, and do not estimate serial end-to-end latency. [NF4 replay](../../results/phase5/exact_action_values.json) · [Phase IV trajectory replay](../../results/phase5/action_values.json)

The additional call-matched diagnostic used the identical per-case schedule of 30 extra forward calls from intact E10. It retained each saved first-order answer, added one or two seeded categorical votes from fresh forwards and broke ties toward the saved answer. A preliminary attempt to recompute the base labels found at least one difference, so freezing the original labels avoided altering that comparison. The diagnostic achieved 14/24 correct, utility .154 and 2,918 optional input tokens versus 18/24, utility .484 and 3,611 tokens for the integrated policy. Matching the number of calls controls one aspect of compute. Prompt-token counts, decoding and the availability of external verification still differ. The score-free action-value refit and retrieval-first remain stronger controls for the incremental contribution of FT02 review. [Call-matched diagnostic](../../results/phase5/matched_sampling.json)

## Hypothesis disposition

H1 has a small positive internal logistic AUROC estimate with uncertainty crossing zero and no advantage for the MLP. H2 has positive development evidence for better probability estimation. H3 is illustrated by improved calibration and poor confidence-only regulation, alongside the formal counterexample. The cohort shift prevents interpreting this as a paired causal effect of calibration on utility. H4 is promising against the original simulated policy and weak against retrieval-first. H5 has positive fixed-candidate evidence with limited sufficiency and correction accuracy and open questions about transfer. H6 lacks support for added utility in the new held-out pilot.
