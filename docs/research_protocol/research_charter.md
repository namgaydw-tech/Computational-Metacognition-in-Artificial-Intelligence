# Research charter

## Identity and purpose

**Title:** Computational Metacognition in Artificial Intelligence: Integrating Philosophical Theories of Cognition with Empirical Reasoning Systems  
**Institution/program:** IIT Kanpur, RISE Winter Research Internship 2026  
**Researcher:** Namgay D Wangchuk  
**Supervisor:** Prof. Lalit Saraswat

The central question is whether an AI system can estimate the reliability of its own reasoning and regulate subsequent behavior—answering, retrieving, revising, or abstaining—without being given hidden answers at inference time.

## Commitments

1. Philosophy constrains the architecture and interpretation; empirical results reciprocally test only operational claims.
2. The frozen Qwen2.5-1.5B-Instruct baseline remains distinct from trained monitors, controllers, and QLoRA extensions.
3. Functional metacognition is an operational property: a meta-level state is causally used to monitor and control object-level processing. It does not entail phenomenal consciousness.
4. The verifier is independent and never sees evaluation-only labels or proof traces.
5. Final test data remains sealed until models, thresholds, retry limits, and primary outcomes are frozen.

## Primary outcome

Reduced reasoning error at comparable coverage and computational cost. Secondary outcomes include calibration, risk–coverage, failure modes, and generalization to held-out theory structures.

## Falsification conditions

The central functional claim is weakened if correctness estimates do not generalize beyond training templates, do no better than raw confidence, or fail to causally improve decisions under matched budgets. A framework that succeeds only when verifier outputs determine the answer supports an external-error-correction explanation more strongly than self-monitoring.

## Scope boundary

No experiment here can establish subjective awareness, phenomenal consciousness, semantic understanding, or human-equivalent introspective access. Generated rationales are behavioral outputs, not privileged traces of internal computation.

## Proposal-access caveat

The governing nine-slide presentation dated 8 December 2026 was referenced but not supplied. The upstream repository had no refs on 14 December 2026. Work is therefore grounded in the detailed execution prompt; slide-specific validation remains pending.

