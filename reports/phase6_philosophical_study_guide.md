# Study guide for the 18 December discussion with Prof. Lalit Saraswat

**Opening claim.** A system can be good at judging whether an answer is correct and still be poor at deciding how to improve it. Ask which component carries information about the system's own reasoning, which component changes that reasoning, and what evidence shows that the change helped.

## Concepts to define aloud

| Concept | Operational meaning in this project |
| --- | --- |
| First-order reasoning | The model produces a candidate for an object-level claim from the evidence it can see. |
| Correctness assessment | A reviewer estimates whether a particular candidate is correct. The candidate may come from the reviewer or from another model. |
| Metacognitive monitoring | Information about the reliability or state of the system's own object-level process is transmitted to a mechanism that can use it. Correctness assessment supplies a candidate signal for this role. |
| Metacognitive regulation | A controller uses observations to choose whether to answer, seek evidence, revise or abstain. The choice should be judged against action consequences and costs. |
| External error correction | An independent verifier can solve the task or signal a disagreement. A discrepancy can serve monitoring when it informs further processing. Replacing an answer with a verifier result also admits a simpler first-order explanation. |
| Functional computational metacognition | A limited attribution to an implemented feedback loop when information about a reasoning state causally helps determine subsequent processing. The empirical question of whether that loop improves outcomes is separate. |

## Primary positions and live objections

**Tim van Gelder.** Separate the hypothesis that cognition consists in dynamical processes from the methodological claim that dynamics explain it well. In this prototype, one can ask whether successive uncertainty estimates change revision, retrieval and stopping over time, or whether the fixed threshold behaves adequately. A one-step intervention cannot distinguish a stable feedback process from a prompt-conditioned predictor. A useful comparison would track path dependence under repeated steps with matched evidence and costs. [The Dynamical Hypothesis in Cognitive Science](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/abs/dynamical-hypothesis-in-cognitive-science/C121F1B65A534F3E7A27075EE489AD1E)

**Gualtiero Piccinini.** A mechanistic account explains a capacity by the organized components, the vehicles they manipulate and the activities their organization enables. Here the candidate, review score and action values have identifiable roles. An objection is that a behavioral comparison establishes only an input-output pattern. Signal replacement and verifier substitution help locate the operative mechanism. They still leave open which internal transformer operations support review. [Physical Computation, introduction](https://academic.oup.com/book/27745/chapter-abstract/197934354)

**David Chalmers.** On the causal organization account, implementation requires correspondence between the formal transitions and counterfactual causal transitions of the system. Replay correctness after a signal swap helps probe that correspondence. A table of matched outputs could be mimicked without implementing the same process. Use the intervention to defend a limited implementation claim about the composite system and leave broader computational sufficiency open. [A Computational Foundation for the Study of Cognition](https://consc.net/papers/computation.html)

**Zenon Pylyshyn.** Computational explanation is an empirical hypothesis. Ask which properties follow from a functional architecture and which from what the system has learned or been told. Adaptation might enhance review by learning the prompt, source prevalence or response prior. Above-chance ranking followed by an always-Correct decision in two joint-training seeds is a concrete example of why the output prior matters. Cross-model candidates and reliability controls help separate the alternatives. The accessible source here is the publisher's account of the book. [Computation and Cognition](https://mitpress.mit.edu/9780262660587/computation-and-cognition/)

**John Flavell.** His framework includes metacognitive knowledge, experiences, goals and strategies. Calibration can express how reliable a model's judgment is in a defined population. Choice of threshold and retrieval policy expresses a strategy under a goal. Neither measurement supplies evidence about experience in the implementation studied here. [Metacognition and Cognitive Monitoring](https://doi.org/10.1037/0003-066X.34.10.906)

**Thomas Nelson and Louis Narens.** Their two-level framework distinguishes information about object-level activity flowing upward from regulation flowing back down. The reviewer can provide the former. The controller realizes the latter by changing access to evidence or requesting a revision. A standalone reviewer on another model's frozen candidate demonstrates a form of assessment. Establishing model-level self-monitoring would require evidence that the model itself uses information about its own computation. [Metamemory: A Theoretical Framework and New Findings](https://sites.socsci.uci.edu/~lnarens/1990/Nelson%26Narens_Book_Chapter_1990.pdf)

## Mathematical distinction and the evidence

Let (a_0) denote answering immediately. Monitoring targets (p(s)=P(Y_{a_0}=1mid s)), the probability that the current candidate is correct. Regulation compares (Q(s,a)=E[R(Y_a)-C(s,a)mid s]) for each available action. (Y_a) denotes the outcome after intervention (a); (C) covers intervention and compute costs. Knowing (p(s)) supplies no general estimate of (Y_a) for retrieval or revision. If two states both have initial correctness probability .6, retrieval might raise it to .9 in the first and leave it at .6 in the second. At cost .1 under a unit reward for correctness, its net advantages are +.2 and −.1. A perfectly calibrated monitor cannot select between those actions from .6 alone.

Reasoning-only and review-only training show a relative specialization signal, with a 19.0-point paired interaction on development. The reasoning-only advantage over review-only on the reasoning task alone remained uncertain. The review-only model reached 75.0% on frozen candidates and transferred less well to its own candidates. On 96 held-out development trajectories the score-free controller and integrated policy each answered 64 correctly, but the former used far fewer optional padded positions. Revision answered 73 correctly. These findings support distinguishing assessment from regulation and leave open when monitoring provides incremental utility.

## Questions to prepare

1. What evidence would distinguish a metacognitive mechanism in the model from one implemented only by the composite pipeline?
2. What does a successful verifier substitution establish, and what comparison would show that internal review changes decisions usefully?
3. If two systems have the same calibration but choose different actions, which causal or informational difference will explain their utilities?
4. Would Van Gelder expect the same conclusion from a repeated retrieval–revision loop? What stable or unstable trajectory would discriminate the explanations?
5. Could response priors explain the trained review advantage? What evidence would count against that explanation after controlling for candidate source and threshold?
6. For a structural generalization claim, which invariances are theoretically meaningful, and which merely remove superficial differences?

Suggested opening for the meeting. Spend the first few minutes on the distinction between knowing an answer may be wrong and knowing what will improve it. Present the cheaper controller comparison as a test of that distinction. Leave custody and enrollment as a brief methods update.
