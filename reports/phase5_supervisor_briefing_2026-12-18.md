# Computational metacognition in artificial intelligence

**Phase VII meeting package.** The [discussion brief](phase7_discussion_brief.md) centers the difference between estimating candidate reliability and estimating intervention value. The [Q&A](phase7_supervisor_qa.md), [primary-source guide](../docs/philosophical_foundations/phase7_theoretical_synthesis.md), and [technical appendix](phase7_technical_appendix.md) support the meeting independently of confirmatory custody. [Expanded development manuscript](phase7_development_manuscript.md)

**Meeting preparation.** Start with the philosophical distinction between assessing the current reasoning and deciding whether a particular action will help. The score-free controller's result is the strongest challenge to attributing improved regulation to review. The v1.1 enrollment rules are now fixed; custody and the reserved-family count remain pending. The theoretical discussion and development-stage manuscript are ready independently of that audit. [Study guide](phase6_philosophical_study_guide.md) · [Development manuscript](phase6_development_manuscript.md)

**Structural audit update.** On development-only material, 96 constructed cases reduced to 12 exact graph forms. The live rehearsal reused those forms, so it provides a check of execution rather than independent structural evidence. The confirmatory family rule needs approval. The meeting can focus on what the current controls already show about the difference between recognizing a faulty answer and deciding whether an intervention will help. [Structural feasibility](phase6_structural_independence.md)

**Metadata audit update.** The existing ProofWriter holdout and its label-free locators passed their source-integrity and exact-overlap checks. Structural independence for the planned confirmatory cohort remains unverified. The development evidence still supports a distinction between assessing correctness and choosing a useful intervention. The empirical question for the meeting is what evidence a controller requires to estimate whether revision or retrieval will pay off. [Metadata audit](phase6_confirmatory_metadata_audit.md)

**Closeout note for discussion.** The prototype combines a Qwen reasoner, an FT02 answer-review adapter, a visible-evidence symbolic verifier, retrieval, and a decision policy that chooses among answering, retrieval, revision and abstention. The question for attribution is which of these components supplies evidence about the candidate and which changes subsequent computation. The live rehearsal matched coverage and optional forwards against repetition. The unresolved scientific question remains the incremental benefit of the monitoring signal over cheaper control strategies. The confirmatory partition is sealed pending an independent metadata inventory and a final execution binding. [Closeout report](phase6_closeout.md) · [Technical appendix](phase6_closeout_technical_appendix.md)

**Discussion brief for Prof. Lalit Saraswat · 18 December 2026**

Namgay D Wangchuk · IIT Kanpur RISE Winter Research Internship 2026

## Research question and working position

Can an artificial reasoning system monitor the reliability of its own answers and use that information to decide when to continue, gather evidence, revise or stop? I use *functional metacognition* for an identifiable feedback loop in which a state about the system's object-level reasoning makes a causal difference to its subsequent reasoning or termination. Demonstrating that this loop makes better decisions is a separate empirical claim.

Nelson and Narens' object/meta distinction gives the model of information flow. Flavell's account motivates distinguishing reliability estimates from goals, strategies and experiences. Piccinini and Chalmers motivate identifying the mechanism and its causal organization. Pylyshyn prompts the question of whether an explicit reliability variable is essential or whether a distributed state could perform the same role. Van Gelder's emphasis on coupled state changes motivates studying longer retrieval and revision trajectories. The present one-action pilot is a narrow test of decision mechanisms. [Sources and philosophical arguments](../docs/philosophical_foundations/phase5_monitoring_and_regulation.md)

## Why monitoring and control should be tested separately

A monitor can accurately estimate whether the original answer is correct while remaining uninformative about whether searching or revising will help. Two answers can each have a 50% chance of being right. Relevant evidence may be available for only one. A controller that sees the evidence opportunity can make a better choice even when its correctness estimate stays the same.

An external verifier can contribute to a composite metacognitive loop when its output informs decisions about the system's first-order candidate. Where the verifier directly solves the proposition, successful correction establishes the verifier's object-level ability. Attributing the regulation to the SLM itself would require an intervention that shows its internal monitoring affects its later computation. Externally supervised review can supply a useful signal, and its utility must be demonstrated in a feedback loop. The project makes no claim about subjective experience.

## Verified development findings

- **Training and review improved on their own tasks.** The official Qwen checkpoint and both Phase IV pilot adapters were reverified. Three Phase V adapters completed 24 actual QLoRA optimizer steps and reloaded with matching tensors. On 144 previously unused development theories, constrained reasoning rose from 62 correct with the base to 103 with reasoning tuning. Candidate review rose from 62 to 107 with review tuning on the same frozen candidates. Joint tuning gave 100 correct reasoning decisions and 108 correct reviews. Its full review answers still made substantial sufficiency and correction errors.
- **Calibration improved probability estimates.** Calibrating maximum class confidence improved Brier score from .266 to .189 with unchanged rank discrimination. An internal logistic monitor had a better Brier score again. Its apparent incremental AUROC gain had uncertainty spanning zero. The full-evidence verifier was at ceiling, so that cohort cannot establish an advantage from internal monitoring over verification.
- **Regulation revealed a different problem.** Across 24 template-held-out trajectories, retrieval-first answered 20 correctly and had highest utility under each declared cost setting. The trained action-value regulator answered 18 correctly and the original controllers answered nine each. Adding the review monitor used 2,984 more optional prompt tokens than the score-free refit and gave the same number right. Unconditional self-critique corrected one case and damaged one.

## Questions for the meeting

1. What should count as the minimal metacognitive capability, and when should evidence for effectiveness be required for attributing it?
2. Where is the explanatory boundary when an SLM, verifier and controller cooperate? Which intervention would justify moving attribution from the composite to the SLM itself?
3. Should the next experiment prioritize longer feedback trajectories or a stronger short-loop comparison in which the verifier sometimes errs and useful evidence is not always recoverable?

## Phase VI replication

An independent reconstruction from visible facts and rules reproduced the archived synthetic verifier judgments in Phases II–V, including both Phase III snapshots. Refitting the Phase III and IV monitors on the rebuilt features reproduced their model hashes, development metrics and learning curves. This resolves the provenance of those verifier values. The categorical checker still has a full-evidence advantage, which limits what its strong performance tells us about monitoring under incomplete or misleading evidence.

All nine Phase VI runs completed and reloaded, three seeds for each training objective. Review tuning averaged 75.0% on fixed-candidate review versus 60.0% for reasoning tuning. The relative difference across the two tasks was 19.0 percentage points. Joint tuning had the highest mean reasoning accuracy, but in two seeds it judged every candidate correct at the fixed threshold while still ranking candidates above chance. This invites a discussion about whether the failure reflects thresholding, training interference, or a difference in what the two tasks measure.

In the new 96-case development trajectory study, FT02 review ranked original-answer correctness better than raw confidence. It ranked potential retrieval and revision corrections worse. Unconditional revision answered 73 correctly. The integrated policy and the score-free action-value controller both answered 64 correctly, with higher utility for the score-free policy. Retrieval sometimes supplied a false premise and degraded the answer. These results illustrate how knowing when reasoning is unreliable can be easier than knowing how to improve it. [Phase VI results](../docs/research_protocol/phase6_development_results.md)

The sealed confirmatory experiment remains pending. The new paired design asks whether training produces review and reasoning specialization on the same theories and across seeds, and whether a reliable review signal helps the system choose an effective intervention under a common compute budget. [Phase VI philosophical argument](../docs/philosophical_foundations/phase6_dissociation_and_attribution.md) · [Verifier audit](../docs/research_protocol/phase6_leakage_incident.md) · [Confirmatory analysis plan](../docs/research_protocol/phase6_confirmatory_protocol.md)
