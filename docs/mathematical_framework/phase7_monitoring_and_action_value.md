# Formal framework · prediction and control

## Variables and information

At time \(t\), an object-level reasoner \(f_\theta\) maps a question and visible evidence \(X_t\) to a candidate \(H_t\) and predictive label distribution \(L_t\). Its maximum label probability is \(c_t=\max_y L_t(y)\). Let \(Y_0=\mathbf1\{H_t\text{ is correct}\}\). A reviewer \(m_\phi(S_t)\) estimates \(p_t=P(Y_0=1\mid S_t)\) using a declared observation \(S_t\). The probability of correctness is a binary event probability, unlike the multiclass score of the chosen label. Calibration on a population means \(E[Y_0\mid p_t]=p_t\) almost surely. Brier loss \(E[(p_t-Y_0)^2]\) and AUROC measure different properties. A constant prevalence-level forecast can be calibrated and still provide no discrimination.

Separate the available observations into internal signals \(I_t\) such as generated candidates or model scores, external signals \(V_t\) such as visible-evidence verifier outputs, and operating state \(B_t\) such as budget and observations acquired so far. A policy may read some or all of these. In the causal picture, \(X_t\to(H_t,L_t)\to S_t\to p_t\to A_t\), with \(V_t,B_t\) feeding observations or the policy. Exogenous facts and the evidence channel also affect action outcomes; retrieval can change \(X_{t+1}\). An offline outcome \(Y_a\), withheld evidence and proof annotations never become inputs to the pre-action policy. Candidate source and verifier evidence are declared separately. Calling a review signal internal to the composite does not establish internal access within the language model.

For each feasible action \(a\), define \(Y_a\) as terminal correctness under that intervention and \(K_a\) as its resource cost. With reward \(R\) and abstention payoff specified separately, define

\[
Q(s,a)=E[R(Y_a,a)-K_a\mid S_t=s],\qquad
\pi^*(s)\in\arg\max_{a\in\mathcal A(B_t)}Q(s,a).
\]

Here \(K_a\) can account for model calls, padded or unpadded token use, retrieval, verifier work and latency. Units must be converted using a declared schedule before combining them. In a multi-step problem, replace the terminal utility with a cost-adjusted continuation value. The existing controller is a fitted policy under bounded actions. No optimality guarantee is assumed for it.

## Proposition 1 · strictly better correctness estimation can have lower optimal decision value

Take equally likely states \(s_1,s_2\) and two feasible actions, answering and retrieval. Immediate answering succeeds with probability .60 in both states. Retrieval succeeds with probabilities .90 and .60 respectively. Use reward one for a correct answer, zero otherwise, and charge .10 only for retrieval. No information beyond the stated signal is available to the decision rule.

| State | Immediate expected utility | Retrieval expected utility | Optimal action with state known |
| --- | ---: | ---: | --- |
| \(s_1\) | .60 | .80 | Retrieve |
| \(s_2\) | .60 | .50 | Answer |

Monitor \(M\) reports .60 in both states, the exact posterior for initial correctness. Monitor \(N\) reports .59 and .61 in the two states. By conditional squared-loss decomposition, \(M\) has Brier loss .24 and \(N\) .2401, so \(M\) is strictly better on that prediction target. Nevertheless, an optimal policy using only \(M\) retrieves in both states and obtains .65. An optimal policy that knows the encoding of \(N\)'s scores can tell the states apart and obtains \((.80+.60)/2=.70\). The result also holds against randomized policies for \(M\), since they form mixtures of its two available constant actions. \(N\)'s probabilities are deliberately miscalibrated. Its action value comes from information in the signal that the optimal forecast for *initial correctness* discarded. This is a constructed counterexample, separate from the experimental observations.

## Proposition 2 · when a signal suffices and when more information helps

For finite actions and states, a signal admits a lossless policy relative to full-state control when each positive-probability signal cell has a feasible action that maximizes \(Q(s,\cdot)\) for all states in that cell (up to null sets). Sufficiency follows by choosing one such action per cell. For necessity, the regret of the chosen action is nonnegative at every state, so zero expected regret requires an action in that intersection within each cell. This condition concerns the action-value ordering, not calibration. It can hold for answer versus fixed-cost abstain if payoffs and the posterior of immediate correctness determine the comparison. The counterexample shows how retrieval can break it.

If policy observation \(T\) can recover \(S\), both observe the same decision problem, the feasible set and costs are unchanged, and the policy class can implement all \(S\)-based decision rules using \(T\), optimal value under \(T\) is weakly greater by inclusion of policy classes. A stricter gain requires the new information to change a beneficial choice on a set of positive probability. Acquisition is worthwhile only if the gain in achievable utility exceeds its additional cost or loss of feasible actions. This is the elementary nested-information case of a decision-theoretic distinction related to Blackwell's comparison of experiments. A lower Brier score for \(Y_0\) is not an information ordering over \((Y_a,K_a)_a\). A misspecified fitted policy can also fail to realize the available value. [Blackwell, “Equivalent Comparisons of Experiments” (1953)](https://doi.org/10.1214/aoms/1177729032)

## Experimental links

| Proposition or measurement | Computational comparison | Identified scope |
| --- | --- | --- |
| \(c_t\) versus \(p_t\) | E07 monitors and E09 fixed-candidate review, with AUROC, Brier loss and threshold results separately | Assessment on recorded development targets. Two joint seeds demonstrate a threshold failure despite ranking signal. |
| \(p_t\) versus intervention benefit | E08/E10 scores for initial correctness versus scores for retrieval and revision corrections | Observed branch outcomes in a constructed setting. Only four retrieval-correction events limit inference. The empirical pattern is consistent with Proposition 1 and does not prove its population premises. |
| Causal dependence of \(\pi\) on \(p_t\) | Fixed-controller constant, shifted, inverted and within-stratum shuffled signals | Intervention identifies decision sensitivity in replay. It cannot localize the SLM's internal mechanism. |
| Incremental utility and costs | Score-free refit, unconditional revision and matched repetition | Changing the whole control package by refitting tests practical incremental value. Token-shape matching controls a narrower resource dimension than total compute or latency. |
| External versus internal access | Verifier-only baseline, visible-evidence verifier and retrieval by selected action | The verifier can directly solve visible parts of the task. Comparisons cannot establish privileged access to latent neural reasoning. |

If a score intervention changes an action at fixed candidate and evidence, it demonstrates local dependence of the implemented policy on the score. A detectable mean benefit requires evaluating terminal outcomes and costs over the relevant target population. The [development evidence](../research_protocol/phase6_development_results.md) supplies pilot measurements. The frozen confirmatory estimand remains the paired terminal error contrast on a shared eligible mask under matched coverage and optional padded-forward constraints.
