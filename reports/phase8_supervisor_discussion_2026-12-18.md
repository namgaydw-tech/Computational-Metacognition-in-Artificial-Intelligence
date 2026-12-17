# 18 December supervisor discussion

**Namgay D Wangchuk · Prof. Lalit Saraswat · IIT Kanpur RISE**

[Nine-slide presentation](../output/pdf/phase8_supervisor_presentation.pdf) · [Editable presentation](../manuscript/phase8_supervisor_presentation.tex) · [Original proposal reconciliation](../docs/research_protocol/proposal_reconciliation.md)

Open with the question of what makes a process meta-level. Use the first seven minutes for the question, philosophical distinctions, formal example, and interpretation of the negative controls. Keep the model demonstrations and implementation audit for questions. The presentation follows the reconciled proposal transcription. The original PPTX was unavailable for inspection.

| Slide | Talk through this point |
| --- | --- |
| 1 · Identity | State the question and the development-stage status. |
| 2 · Aim | Give a first-order entailment example. Then distinguish a multiclass label probability from an estimate that the produced label is correct. Explain regulation as deciding what happens next. |
| 3 · Architecture | Draw the candidate-to-assessment and assessment-to-controller paths. An external verifier can supply correction directly. It can inform composite monitoring when its discrepancy bears on the reasoner's activity and feeds back into later processing. |
| 4 · Measures and mathematics | In two states immediate correctness is the same, but retrieval can help in only one. Show the two Brier losses and optimal utilities. Explain that the less calibrated score carries an extra state tag. |
| 5 · Philosophy | Give one explanatory test per philosopher. Pylyshyn asks about process, Piccinini about mechanisms, Chalmers about counterfactual implementation, and van Gelder about temporal organization. Flavell's human framework extends beyond the measured roles. Nelson and Narens provide the information-flow distinction. |
| 6 · Data and training | Identify the shared frozen candidates, three seeds per objective, and limited meaning of own-output review. Joint behavior can reflect threshold, prior, or training interference. The interaction is exploratory. |
| 7 · Evaluation | Present the negative result before the matched-repeat advantage. Discuss why a score can change decisions without improving utility. Use the archived padded positions and separate latency, unpadded positions, and verifier work. |
| 8 · Progress | Distinguish the full 96-case replay from the offline and live 76-case rehearsals. The offline counts are 26 vs 33 errors. The live counts are 27 vs 32 errors. Both use four original groups for the exact sign-flip statistic. |
| 9 · References and discussion | Ask where to place the relevant system boundary, and what measurement would distinguish internal monitoring from candidate rereading. Treat the custody gate as a separate methods item. |

**If asked what the negative result contributes**, explain that it tests a claim stronger than predictive performance. It identifies the need to compare the policy with a cheap refit and simple action rules, and to specify what helps recover from an error under the available costs.

**If asked what remains unresolved**, point to the reviewer's access route, candidate-source transfer, action-specific intervention value, temporal feedback, and independent generalization. The evidence concerns functional behavior at the composite boundary. It supplies no evidence of subjective awareness or privileged introspective access.

**If asked about custody**, refer to the frozen v1 and v1.1 terms. A verified independent operator or attested isolated environment and a certified parent-template adapter are prerequisites. Enrollment and final inference have separate authorization.

[Preserved Phase VII Q&A](phase7_supervisor_qa.md) · [Two-page Phase VII summary](../output/pdf/phase7_research_summary.pdf) · [Argument matrix](../docs/philosophical_foundations/phase8_argument_matrix.md) · [Custodian packet](../docs/research_protocol/phase8_independent_custodian_handoff.md)
