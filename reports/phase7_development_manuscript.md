# Computational metacognition in artificial intelligence

## Integrating philosophical theories of cognition with empirical reasoning systems

**Development-stage manuscript · internal draft**

Namgay D Wangchuk · IIT Kanpur, RISE Winter Research Internship 2026

Supervisor · Prof. Lalit Saraswat

### 1. Abstract

When does estimating reasoning reliability improve the decision to revise, retrieve evidence or stop? We distinguish correctness assessment, monitoring and regulation by their targets and causal roles. A counterexample shows that a better correctness forecast can yield lower optimal decision value when its signal discards information about potential interventions. On 144 development theories, reasoning and review showed relative specialization across three training seeds per objective. The integrated policy and a score-free controller each answered 64 of 96 constructed trajectories correctly. The latter consumed fewer optional padded input positions and achieved higher utility under the reported costs. Live rehearsal gave 27 versus 32 errors across 76 eligible cases under matched optional forwards (four-family exact \(p=.125\)). The evidence supports separate tests of assessment, sensitivity and incremental control value. Confirmatory custody and enrollment remain pending.

### 2. Introduction and motivation

A system may report low confidence, critique a candidate, acquire evidence or substitute a verifier's answer. Successful replacement alone leaves open whether information about its own process guided the replacement. Better laboratory review accuracy also leaves open whether review helps select a useful action when computation is costly. These unresolved links motivate the formal decomposition and experiments.

### 3. Philosophical foundations

Nelson and Narens distinguish object-to-meta monitoring from meta-to-object control. Flavell situates metacognitive knowledge alongside experiences, goals and strategies. This study operationalizes some functional roles and measures no experience. Van Gelder's nature and knowledge hypotheses distinguish what cognitive agents are from what explains their behavior. Our one-intervention traces cannot establish the stability or history dependence of a longer reasoning loop. [Nelson and Narens, 1990](https://www.sciencedirect.com/science/article/pii/S0079742108600535) · [Flavell, 1979](https://doi.org/10.1037/0003-066X.34.10.906) · [van Gelder, 1998](https://doi.org/10.1017/S0140525X98001733)

### 4. Critical literature review

Piccinini identifies organized components, vehicles and functions in concrete computation. Chalmers tests whether formal transitions correspond to a counterfactually supported causal organization. Those views motivate specifying which signal is available to the controller and testing what changes when that signal is perturbed. Pylyshyn's strong-equivalence challenge cautions that matching task outputs can leave the underlying process unidentified. The critical analysis uses accessible Oxford excerpts, Chalmers' author manuscript, the MIT Press description of Pylyshyn's 1984 book and his distinct 1980 primary article. Full-book chapter-level analysis remains unavailable for the two monographs. [Source analysis and objections](../docs/philosophical_foundations/phase7_theoretical_synthesis.md)

### 5. Conceptual definition and contribution

First-order cognition denotes the restricted function of arriving at an object-level conclusion. Correctness assessment targets a candidate, including one produced elsewhere. Monitoring supplies information about the relevant system's reasoning activity. Regulation uses information to change subsequent processing. External correction may independently solve the problem or supply a discrepancy that participates in a monitoring loop.

Functional computational metacognition is attribution of a realized object-to-meta and meta-to-object loop with a causal information path. A separate question is whether the loop yields a net benefit. The philosophical distinction between monitoring and control predates this project. The contribution is an operational decomposition, an exact prediction-versus-action counterexample, and development comparisons that measure assessment, sensitivity and incremental control value separately.

### 6. Questions and competing hypotheses

Does training for review produce relative task specialization? Candidate difficulty, learned label priors and formatting provide alternatives. Does a controller use the review score? Fixed-policy perturbations test sensitivity. Does this improve decisions at comparable costs? The score-free refit and matched repetition represent different alternatives. Are externally supplied signals sufficient in some environments? Visible verification may solve parts of the task, while evidence recoverability can govern action value independently of current correctness.

### 7. Mathematical formalization

The reasoner emits \(H\) and a predictive distribution \(L\). Maximum label probability \(c=\max L\) differs from estimated correctness \(p=P(H\text{ correct}\mid S)\) given meta-state \(S\). Calibration and ranking are distinct. Given potential terminal correctness \(Y_a\), reward \(R\) and cost \(K_a\), a regulator compares \(Q(s,a)=E[R(Y_a,a)-K_a\mid S=s]\) over feasible actions. The formal framework separates internal signals, external verifier evidence and post-action observations.

If immediate correctness is .60 in two equally likely states, retrieval may raise it to .90 in one and leave it at .60 in the other, at cost .10. A constant, exact correctness forecast yields best attainable policy utility .65. A state-distinguishing but less accurate forecast of .59 and .61 supports best utility .70. The proof distinguishes forecast loss from information about action ordering. It states sufficiency and a nested-information guarantee under fixed costs and feasible actions. [Definitions, proofs and experiment mapping](../docs/mathematical_framework/phase7_monitoring_and_action_value.md)

### 8. Computational architecture

The pinned Qwen reasoner emits a constrained first-order label. FT02 can review the candidate given visible evidence. A symbolic verifier receives only admissible evidence. The fitted controller chooses answer, retrieval, revision or abstention. BM25 search supplies a document only after the search decision. Offline scoring has a separate target ledger. UNKNOWN denotes an open-world semantic label; abstention is the decision to withhold a label. [Architecture](../docs/architecture/system.md)

### 9. Dataset construction and integrity

Development evidence includes exposed ProofWriter partitions and authored logical scenarios. Regulation used 144 fitting trajectories and 96 evaluation trajectories across four development rule families, with modes including retrievable, redundant, misleading and unavailable evidence. Candidate gold labels, withheld facts and proof annotations are outside the pre-action controller input. A historical verifier feature depended on reference labels. Independent evidence-based reconstruction of 130 archived entries produced identical numeric values and recreated two historical fitted monitoring sets. This reconciles provenance without excusing the original dependency. [ProofWriter](https://aclanthology.org/2021.findings-acl.317/) · [Remediation audit](../docs/research_protocol/phase6_leakage_incident.md)

### 10. QLoRA methodology

The base is Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306. NF4 holds the base fixed while low-rank adapters are trained. FT01-V2, FT02-V2 and FT03 specialize in reasoning, review and both objectives. Phase VI crosses these objectives with seeds 20261218, 20261219 and 20261220. All nine replications completed 24 steps with the inherited validation schedule and passed reload and tensor-equality checks. This bounded budget is suitable for probing the objectives and seed variation at this scale. [QLoRA](https://arxiv.org/abs/2305.14314) · [Run registry](../results/phase6/run_registry.json)

### 11. Experimental design

E01–E06 preserve direct reasoning, self-critique, repeated sampling, independent verification, the original full framework and ablations. E07–E10 cover learned monitoring, regulation, adapters and integration. First-order evaluation constrains True, False and Unknown; frozen-candidate review constrains Correct and Incorrect. A separate diagnostic examines basic format. Refit, within-controller perturbation and matched repetition address practical incremental value, local sensitivity and alternative compute allocation, respectively. [Experiment register](../docs/research_protocol/phase6_development_results.md)

### 12. Development-stage empirical results

| Objective | Reasoning | Fixed-candidate review |
| --- | ---: | ---: |
| Frozen Qwen | 43.1% | 43.1% |
| Reasoning-only | 61.3% | 60.0% |
| Review-only | 57.4% | 75.0% |
| Joint | 66.0% | 53.2% |

The archived candidates were correct 43.1% of the time, making always-Incorrect 56.9% accurate. Review-only reached .723 balanced accuracy and .810 AUROC on shared candidates. On its own outputs those values were .643 and .685. Source prevalence and difficulty differ, so this is an own-output transfer diagnostic rather than a controlled measure of privileged self-access. [Paired results](../results/phase6/paired_development.json)

### 13. Multi-seed replication

The paired specialization interaction was +19.0 percentage points (exploratory crossed-bootstrap 95% interval +5.8 to +32.0). Review-only exceeded reasoning-only on shared review by +15.0 points [8.3, 22.2]. The reasoning-only edge on reasoning was +3.9 [−7.6, 14.6]. Two joint seeds always predicted Correct at the fixed review threshold despite preserving some ranking ability. Calibration, response prior and objective interference remain competing explanations. Three seed blocks cannot establish a symmetric cognitive dissociation.

### 14. Monitoring–regulation dissociation

| Controller | Correct /96 | Optional padded positions | Mean utility |
| --- | ---: | ---: | ---: |
| Direct | 53 | 0 | .104 |
| Score-free refit | 64 | 3,360 | .311 |
| Integrated review | 64 | 25,984 | .283 |
| Matched seeded repetition | 56 | 25,984 | .139 |
| Matched greedy repetition | 62 | 25,984 | .264 |
| Unconditional revision | 73 | 21,504 | .378 |

These rows have full coverage. Integrated and matched repetition used 116 optional case-level forwards each. Optional padded positions differ from total compute. FT02 review ranked initial correctness better than raw confidence but ranked retrieval and revision corrections worse on these trajectories. There were four retrieval-correction events, limiting interpretation. A separate live rehearsal on 76 eligible cases matched 95 optional forwards per arm and recorded 27 versus 32 errors, with four-family \(p=.125\). It is distinct from the offline rehearsal and the 96-case replay. [Regulation record](../results/phase6/regulation.json) · [Live rehearsal](../results/phase6/closeout_live.json)

### 15. Causal and mechanistic interpretation

Fixing the score at .5 changed 14 actions and retained 64 correct answers; inversion changed 56 actions and yielded 60. Within-stratum shuffling gave mean utility .284 versus .283 intact. The score causally enters this implemented policy, while its contribution to useful choices is unsupported by these contrasts. The score-free refit changes the fitted policy as well as its input. It identifies a practical comparison of packages; a fixed substitution estimates local dependence. Neither localizes the neural operations producing the assessment.

### 16. Philosophical discussion

An evidence checker, a review head and an action policy can each explain a part of the observed performance. Attributing the loop to the composite accounts for the measured causal interfaces. A stronger model-level attribution would need tests that distinguish access to internal reasoning from rereading an emitted candidate. Studying long chains of monitoring and control would also test history and timing that the current task lacks. The negative controls bear directly on utility and leave broader questions about the nature of cognition open.

### 17. Counterarguments and competing explanations

The review score may contain useful information that this controller failed to exploit. Visible verification and evidence cues may make review redundant here. The joint classifier could rank candidates usefully under a different preregistered threshold. These interpretations motivate independent calibration and interventions on availability at matched candidate confidence. Neither a higher review score nor an action change alone settles those disputes.

### 18. Threats to validity

Constructed cases are clustered and share generators and grammar. The exact rehearsal test uses four original design groups and has coarse resolution. The later v1.1 exercise grouped the development trajectories into two conservative skeletons, both reused in the live rehearsal. The recorded p-value cannot establish structural independence under v1.1. Public benchmark provenance does not settle base pretraining exposure. Outcome labels measure conclusions rather than hidden proof validity. Fitted utilities and costs are environment-specific. Padded shapes and match counts leave differences in unpadded input, measured latency and verifier work.

### 19. Confirmatory evaluation limitations

V1 and v1.1 remain frozen. A verified independent custodian or suitable isolated worker and a certified parent-template adapter are missing. The project has not measured reserved family eligibility, enrolled the required 960 cases across at least 120 independent families, or registered a final execution manifest. No confirmatory run is authorized. [Custody gate](../docs/research_protocol/phase6_custodian_handoff_v1_1.md)

### 20. Conclusion and future research

The project shows how to separate scoring an answer, measuring a controller's response, and estimating an intervention's practical value. The negative regulation controls are integral to that contribution. Next scientific questions concern action recoverability, transfer of the review signal across candidate sources, and whether feedback is robust over longer trajectories. The sealed test remains an independent evaluation of the frozen comparison after verified custody.

### 21. Verified references

- Van Gelder, T. (1998). *The Dynamical Hypothesis in Cognitive Science*. [Primary article](https://doi.org/10.1017/S0140525X98001733)
- Piccinini, G. (2015). *Physical Computation: A Mechanistic Account*. Oxford University Press. [Publisher and extracts](https://academic.oup.com/book/27745)
- Chalmers, D. J. *A Computational Foundation for the Study of Cognition*. [Author manuscript](https://consc.net/papers/computation.html)
- Pylyshyn, Z. W. (1984). *Computation and Cognition: Toward a Foundation for Cognitive Science*. MIT Press. [Publisher record](https://mitpress.mit.edu/9780262160988/computation-and-cognition/)
- Pylyshyn, Z. W. (1980). *Computation and cognition: issues in the foundations of cognitive science*. [Primary article](https://doi.org/10.1017/S0140525X00002053)
- Flavell, J. H. (1979). *Metacognition and cognitive monitoring: A new area of cognitive-developmental inquiry*. [Primary article](https://doi.org/10.1037/0003-066X.34.10.906)
- Nelson, T. O., and Narens, L. (1990). *Metamemory: A theoretical framework and new findings*. [Primary chapter](https://www.sciencedirect.com/science/article/pii/S0079742108600535)
- Blackwell, D. (1953). *Equivalent Comparisons of Experiments*. [Primary article](https://doi.org/10.1214/aoms/1177729032)
- Tafjord, O., Dalvi Mishra, B., and Clark, P. (2021). *ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language*. [Primary article](https://aclanthology.org/2021.findings-acl.317/)
- Dettmers, T., Pagnoni, A., Holtzman, A., and Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. [Primary preprint](https://arxiv.org/abs/2305.14314)
