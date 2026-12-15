# Phase VI development results

The confirmatory data were not accessed. The Phase V artifacts are immutable. This study changes LoRA initialization and Trainer seed together across independently initialized replications, retains the original validated objectives and budgets, and scores each of the 144 development theories once per model condition. Variability over those same theories is paired across variants and across training seeds.

## Seeded training

All nine runs completed 24 optimizer steps on the RTX 4050, selected checkpoints by the unchanged Phase V validation schedule, and reloaded with identical adapter tensors and zero probe drift for each saved artifact. The three seeds are numeric identifiers 20261218, 20261219 and 20261220. The common Qwen source revision and exact input data hashes are in the run registry. Relative to the Phase V historical procedure, Phase VI explicitly seeds the LoRA initialization before setting the Trainer's seed, so the new runs estimate the variability of that controlled procedure.

| Objective | Training loss range | Selected validation loss range | Processed input token range | Peak allocated GiB | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning | .475–.593 | .508–.560 | 15,707–15,757 | 2.47–2.50 | 102.0–102.5 |
| Review | .501–.564 | .140–.170 | 18,264–18,796 | 2.55 | 95.4–105.8 |
| Joint | .614–.701 | .248–.341 | 17,130–18,144 | 2.55 | 96.9–102.4 |

Losses have different target lengths and meanings across objectives. The registry records individual data hashes, adapter hashes, hardware allocation, optimizer counts, loss, time and reloaded probe values. Full optimization histories and resume checkpoints stay local. The training and scoring logs record the missing-Triton FLOP-count warning and bitsandbytes deprecation warning. The qualitative findings use measured token counts and timing. [Run registry](../../results/phase6/run_registry.json)

## Paired reasoning and review design

The reasoning task constrains the first token to True, False or Unknown. The review task supplies the candidate as additional input and constrains to Correct or Incorrect. This permits replicated comparisons with a common parser and a common set of 144 theories. The shared-candidate comparison uses archived frozen Qwen candidates. The same reviewer also judges each seed's base outputs, its own outputs and the other tuned variants' outputs. The latter comparisons vary candidate prevalence and error difficulty, so their accuracies are descriptive. They measure review of a candidate from the corresponding model, with a distinct stronger claim about internal self-monitoring left open.

Free generation is a separate deterministic 24-case diagnostic, sampled every sixth row. Review metrics retain class prevalence, majority accuracy, balanced accuracy, sensitivity, specificity, AUROC, AUPRC, Brier and ECE. A confidence-matched check greedily pairs correct and incorrect candidates with the same first-order label and scores within a .05 caliper. The main paired accuracy contrasts resample theory IDs and the training seeds as crossed blocks. Within-seed exact McNemar tests have a Holm correction over the four pairwise contrasts. The specialization interaction compares the reasoning specialist's edge on the object-level task and the review specialist's edge on fixed-candidate review. Even when the behavioral interaction is robust, the experiment has three seed blocks and gives limited precision about training variability.

| Condition | Reasoning correct /144 per seed | Review correct /144 per seed | Mean reasoning | Mean review |
| --- | --- | --- | ---: | ---: |
| Frozen | 62, 62, 62 | 62, 62, 62 | 43.1% | 43.1% |
| Reasoning specialist | 97, 84, 84 | 86, 84, 89 | 61.3% | 60.0% |
| Review specialist | 82, 81, 85 | 109, 107, 108 | 57.4% | 75.0% |
| Joint | 92, 92, 101 | 62, 106, 62 | 66.0% | 53.2% |

The estimated paired specialization interaction was **+19.0 percentage points** with an exploratory crossed bootstrap interval of **+5.8 to +32.0**. The review specialist's review advantage over the reasoning specialist was +15.0 points [8.3, 22.2]. The reasoning specialist's reasoning advantage was +3.9 points [−7.6, 14.6]. Both specialist objectives raised object-level accuracy over the frozen model. This is evidence of relative task specialization, with weak evidence for the reasoning-only leg of a symmetric dissociation. All tuned runs parsed all 24 free reasoning and review generations, while the base missed 12 reasoning and four review parses. The improvement in constrained scores already accounts for basic formatting.

| Fixed-candidate reviewer | Balanced accuracy | Sensitivity | Specificity | AUROC | AUPRC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | .500 | 1.000 | .000 | .685 | .673 | .553 | .556 |
| Reasoning specialist | .545 | .156 | .935 | .613 | .585 | .262 | .167 |
| Review specialist | .723 | .527 | .919 | .810 | .804 | .176 | .104 |
| Joint | .580 | .925 | .236 | .781 | .787 | .345 | .369 |

Frozen candidates were correct in 43.1% of cases, so always answering Incorrect gives 56.9% conventional accuracy. A high conventional score need not reflect useful sensitivity to both labels. The joint model had the highest mean reasoning accuracy, with its paired edge over the reasoning specialist imprecise at +4.6 points [−4.9, 16.0]. At the fixed review threshold it predicted Correct for every candidate in two of three seeds, even though rankings retained signal. Its review accuracy standard deviation was 17.6 percentage points versus .7 for the review specialist. Joint preservation of both capabilities is therefore unstable under the fixed review threshold. This failure supports a calibration or threshold explanation alongside possible training interference.

On its own model-produced candidates, the review specialist had mean balanced accuracy .643 and AUROC .685. On reasoning-specialist outputs these fell to .617 and .632. For comparison, the same reviewer had .723 and .810 on frozen outputs. Candidate correctness prevalence differed across these sources, and the failures were not exchangeable. On the 19 shared-candidate confidence-matched pairs, the review specialist averaged .535 balanced accuracy and .643 AUROC. That smaller diagnostic retains some ranking signal, while the threshold advantage largely shrinks. All of this leaves open differences in prompt priors, candidate difficulty and transfer. It establishes a capacity to judge fixed proposals and measurable self-evaluation of the model's own output, with no independent evidence of introspective access. [Individual draws, class and depth breakdowns, and paired intervals](../../results/phase6/paired_development.json) · [Review reliability curves](../../results/phase6/review_reliability.png)

## Expanded trajectory study

The development replay used 144 training and 96 evaluation trajectories. The four held-out rule families use two-stage entailment with conjunctive or chained conditions, distinct from the grammar used for trajectory fitting. Each family has three lexical templates and eight evidence modes. The mode frequencies were fixed before scoring. Only the search action received a retrieved document. Among the available documents were genuinely diagnostic premises, redundant documents and assertions that contradict the complete theory. The direct and optional model passes were padded to 224 input positions. They used one constrained label decision at the final token and generated zero new autoregressive output tokens. The comparisons distinguish scenario-level forwards from batched calls. Timing is batch-amortized.

| Policy at cap 448 | Correct /96 | Coverage | Mean utility | Optional padded input positions |
| --- | ---: | ---: | ---: | ---: |
| Direct | 53 | 100% | .104 | 0 |
| Unconditional revision | 73 | 100% | .378 | 21,504 |
| Retrieval-first | 53 | 100% | .056 | 8,064 |
| Visible verifier only | 60 | 100% | .250 | 0 |
| Original threshold or simulated controller | 20 each | 50% | −.282 | 8,064 each |
| Confidence-based action value | 64 | 100% | .311 | 3,360 |
| Refitted action value without a monitor | 64 | 100% | .311 | 3,360 |
| Intact FT02-V2 review + action value | 64 | 100% | .283 | 25,984 |
| Matched seeded repeated reasoning | 56 | 100% | .139 | 25,984 |
| Matched greedy repeated reasoning | 62 | 100% | .264 | 25,984 |

The intact and matched repetition arms use exactly 116 optional case-level forwards and the same coverage. Their unpadded inputs differ (18,433 versus 16,407), as do symbolic work, retrieval calls, and measured latency. They therefore match in forward schedule and padded input shape. This Phase VI repeat variant samples constrained labels with temperature 0.7 on three independently worded, evidence-preserving prompts. It retains the original first-order answer in tie resolution. Greedy repeat gives a sensitivity check. The original E03 specification is retained as historical context.

At this budget, the intact policy beat matched stochastic repetition in four-family exploratory resampling [+.058, +.229] utility. It fell below the refit without a monitoring signal [−.030, −.027]. It was also behind unconditional revision on this grammar. Those comparisons answer different questions. A gain over generic repetition does not establish a gain from the review score. The score-free policy achieved the same endpoint accuracy with a smaller token bill.

Removing the internal signal by refitting matched the confidence action-value decisions. Holding FT02 review computation constant, a fixed .5 changed 14 choices while leaving 64 correct. Inversion changed 56 choices and had 60 correct. A +.15 score shift changed four choices and still had 64 correct. Within-stratum shuffling changed about 8.6 choices on average and gave utility .284, close to the intact .283. These interventions show that the regulator responds to the score. The near equivalence to conditional shuffling and the cheaper refit's stronger utility limit any claim of useful internal monitoring.

There were 23 wrong-to-right revisions and three right-to-wrong revisions. The initially correct responses in the withheld positive-evidence mode often happened to match the complete-theory label despite missing support. In the recoverable negative mode, retrieval improved from 4 to 8/12, while revision achieved 10/12. In the misleading-document mode, retrieval worsened from 4 to 0/12 despite 12 nominal hits. In the unavailable-evidence mode, the reference was Unknown for all 12 and the Qwen action outputs never got it right. The independent visible verifier returned Unknown in that mode. The original controllers' 48 abstentions each had a large total-coverage penalty. These outcomes distinguish retrieving text, retrieving relevant evidence, recovering a correct answer and abstaining when the evidence path is exhausted.

FT02 review ranked initial correctness at AUROC .682 versus .645 for raw confidence. Ranking actual retrieval corrections was .764 versus .783 respectively, based on four events. Ranking revision corrections was .740 versus .802, based on 23 events. More useful evidence about current correctness did not imply more useful evidence about intervention value. Absolute values depend on a single constructed benchmark, four effective development families, the fixed caps and the chosen costs. Across all three cost settings at 448, action value without FT02 review scored about .311 while integrated FT02 review scored .283–.285. [Regulation aggregates](../../results/phase6/regulation.json) · [Budget–performance curves](../../results/phase6/regulation_budget_curves.png)

The separate development rehearsal of the prospective common-coverage endpoint selected 76 of 96 trajectories by initial confidence, with floor rounding and evidence-mode quotas. Both arms spent 95 optional forwards and 21,280 padded positions across that same mask. Intact review answered 50 correctly versus 43 for repeated reasoning, a paired error difference of −9.2 percentage points. The exact two-sided family sign-flip test gave `p=.125` over just four clusters. This is a rehearsal result, and substantive confirmatory inference requires the separately planned larger independent cohort.

A synchronized component rehearsal on the first development case in each of eight evidence modes measured serial median latency of 116 ms for reasoning and 186 ms for FT02 review. An eight-case batch took 392 ms and 532 ms respectively. These measurements include prompt encoding and one padded forward while excluding checkpoint loading, retrieval, controller orchestration and any ordinary report persistence. [Serial and batched latency](../../results/phase6/latency_rehearsal.json)

## E01–E10 continuity

| Experiment | Phase VI evidence and scope |
| --- | --- |
| E01 Direct | Shared 144-theory paired evaluation and 96-case template-held-out direct baseline. |
| E02 Self-critique | Observed revisions, classified as successful or harmful on fixed first answers. |
| E03 Repeated sampling | Versioned Phase VI matched-shape and matched-forward baseline. Historical original remains preserved. |
| E04 External verifier | Evidence-derived historical annotation replay and 96-case visible verifier-only control. |
| E05 Complete framework | Original threshold controller retained and compared at the same cap. |
| E06 Ablations | Intact, removal, constant, inversion, shifted and within-stratum shuffled signals. |
| E07 Monitoring | Historical MC01–MC06 independently refitted, with learned SLM review discrimination and calibration scored separately. |
| E08 Learned regulation | Original simulated-state control retained and compared to trajectory-trained action values. |
| E09 QLoRA | Three independent seeds each for reasoning-only, review-only and joint training. |
| E10 Integrated | Frozen FT02-V2 review used in a fitted trajectory controller with recorded computational costs. |
