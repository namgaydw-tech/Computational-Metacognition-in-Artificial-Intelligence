# Computational metacognition in artificial intelligence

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

The sealed confirmatory experiment remains pending. The main open empirical requirements are more independent templates, replication across adapter training seeds and matched compute comparisons against repeated reasoning. [Development results](../docs/research_protocol/phase5_development_results.md) · [Confirmatory readiness](../docs/research_protocol/phase5_confirmatory_readiness.md)
