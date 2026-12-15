# Phase VI development results

The confirmatory data were not accessed. The Phase V artifacts are immutable. This study changes LoRA initialization and Trainer seed together across independently initialized replications, retains the original validated objectives and budgets, and scores each of the 144 development theories once per model condition. Variability over those same theories is paired across variants and across training seeds.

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
