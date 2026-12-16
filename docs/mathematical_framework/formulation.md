# Mathematical formulation draft

## Closeout · probabilities, intervention value and the common-coverage estimand

Let `S` be the visible reasoning state, `Y^a` the terminal correctness under action `a`, and `C^a` its computational and intervention cost. The monitor estimates `p(S)=Pr(Y^answer=1 | S)`; the controller uses quantities of the form `Q(S,a)=E[2 Y^a - 1 - C^a | S]` for answering actions and an explicit abstention value. A review score forecasts an event about a candidate. The optimal next action additionally depends on the joint distribution of action outcomes and costs.

Suppose two equally common states share perfectly calibrated `p=.5`. Retrieval raises correctness to 1 in state A and leaves it at .5 in state B. It costs .1 utility units. The net retrieval advantages are .9 and −.1. Acting only on `p` makes the same decision in both states and loses at least .05 expected utility relative to selective retrieval. Estimating `p` exactly cannot distinguish the states. Improvement in Brier score for `Y^answer` therefore has no general monotonic relationship to improvement in expected policy utility. When choices are limited to answer or abstain and both utilities depend only on `p`, a calibrated correctness score can be sufficient under the specified costs.

In the rehearsal, define an eligibility indicator `M_i` from the initial label score and the common mode-specific quota. A missing terminal label inside the mask has error one. The primary rehearsal estimand is `Σ M_i(e_integrated,i − e_repeat,i) / Σ M_i`. Each eligible trajectory contributes one paired error difference. Bootstrap structural families rather than individual rows and interpret the sign-flip test under the exchangeability condition stated in the protocol. Compute accounting separates a case-level forward, its padded shape, actual unpadded input, decoded tokens, symbolic work and elapsed latency. Matched padded shape controls one resource dimension. It leaves the realized resource vector measurable rather than presuming equal expenditure in every dimension.

## Phase IV estimands and adapter objectives

For a fixed evidence and candidate state, compare two policies by evaluating actual branch outcomes with identical resource limits. If S is a monitor score, rank by S, a constant, a permutation of S or 1−S, holding the first-order outputs fixed. With k answers selected from n cases, coverage is k/n and selective risk is the fraction of selected answers that are incorrect. A separate intervention grants revision to the k lowest scores and retains the direct output elsewhere. The first estimates usefulness for selection at fixed coverage and the second estimates usefulness for allocating a fixed number of revision calls. Token budgets can still differ.

For the constructed trajectories, action utility uses the observed terminal label paired with a complete-environment logical target. Loss equals unit misclassification loss plus the action cost. Abstention has its own loss. The policy sees confidence, observable evidence availability and the verifier summary before acting. Outcome targets and evidence obtained after retrieval enter evaluation and training supervision only.

For QLoRA, each selected attention projection uses the frozen NF4 base weight Wq and a trainable update (alpha/r)BA. In this pilot r=8 and alpha=16 for query, key, value and output projections. The supervised objective is mean token cross-entropy over response tokens only. FT01 answers a claim from evidence. FT02 judges a displayed candidate, assesses sufficiency and gives a revised label. FT02 includes correctness outcomes derived from actual Qwen candidates. E09 uses a frozen NF4 arm from the exact checkpoint to hold the loading configuration fixed across adapters.

## Phase III information and policy estimands

Let I contain the probability assigned to the emitted candidate, top-two margin, entropy and sampled agreement. Let V contain verifier agreement and conflict. MC03 and MC04 estimate correctness from I, MC05 from V, and MC06 from both. The confidence feature uses the probability of the emitted label, with zero assigned to an unparsed outcome. The audit checks for disagreements between that label and the canonical-label argmax. Gold-derived completeness and proof depth are excluded from all fitted features.

The controlled action model estimates a distribution over actions given the observed state. Supervision minimizes disclosed simulated loss L(a,s) over feasible actions. The deployment mask depends only on remaining budgets. Simulated regret is L(predicted action,s) minus the minimum feasible loss. On reasoning trajectories, report selective risk, coverage and observed compute separately using paired instances.

An intervention on a monitor value holds the candidate, verifier, accessible evidence and budget fixed. A change in action measures causal sensitivity of the implementation. Reliability improvement requires a separate outcome contrast at comparable coverage and cost. Paired bootstrap resampling draws theories and keeps every question in each drawn theory together.

## 1. First-order system

Let an instance be (x=(q,E,F,R)): query (q), accessible evidence (E), facts (F), and rules (R). A frozen reasoner (f_\theta) returns candidate (\hat y\), class distribution (p_\theta(y\mid x)) over (\mathcal Y=\{T,F,U\}), optional rationale (r), and observable metadata (z). The rationale is not assumed faithful.

## 2. Monitoring variables

Maximum confidence (c=\max_y p(y\mid x)); entropy (H(p)=-\sum_y p_y\log p_y); margin (m=p_{(1)}-p_{(2)}). For (K) sampled answers (y_1,\ldots,y_K), agreement (a=K^{-1}\max_y\sum_k\mathbf 1[y_k=y]). A monitor (g_\phi) maps permitted features (s=(p,H,m,a,e,v,d,\ldots)) to (\hat\eta=P(\hat y=y^*\mid s)), the estimated probability that the candidate is correct. In general, (\hat\eta\neq c).

Logistic monitoring uses (\hat\eta=\sigma(w^\top s+b)) and minimizes binary cross-entropy (L=-\sum_i[t_i\log\hat\eta_i+(1-t_i)\log(1-\hat\eta_i)]), where (t_i=\mathbf1[\hat y_i=y_i^*]). An MLP is a nonlinear comparison. Variants exclude verification features to test dependence.

Temperature scaling learns (T>0) on calibration data and uses (p_T(y)=\mathrm{softmax}(\ell_y/T)) for logits \(\ell\). Logistic (Platt) calibration fits an affine log-odds transformation. Calibration data are disjoint from monitor training and final test.

## 3. Symbolic verification

A literal is (p) or explicit complement (\neg p). A rule (A\to b) has finite antecedent set (A) and head (b). Define closure (C_0=F), (C_{t+1}=C_t\cup\{b:(A\to b)\in R, A\subseteq C_t\}), terminating at least fixed point (C^*) for finite vocabularies. For query literal (q):

\[
V(q)=\begin{cases}
\mathrm{TRUE}&q\in C^*,\bar q\notin C^*\\
\mathrm{FALSE}&q\notin C^*,\bar q\in C^*\\
\mathrm{UNKNOWN}&q\notin C^*,\bar q\notin C^*\\
\mathrm{CONFLICT}&q\in C^*,\bar q\in C^*.
\end{cases}
\]

No principle of explosion is applied. Proof traces record fired rules but are withheld from inference unless explicitly permitted as verifier output.

## 4. Retrieval and regulation

For query terms (Q) and document (D), BM25 score is the standard sum of inverse-document-frequency-weighted saturated term frequencies with fixed (k_1,b). Corpus version (h_C), query, rank, score, and provenance are logged. Retrieval is bounded by document and cycle budgets.

Meta-state (M_t=(\hat\eta_t,H_t,a_t,e_t,v_t,B_t,A_{<t})) includes correctness estimate, uncertainty, evidence/verification state, remaining budget, and action history. Policy (\pi(a\mid M_t)) chooses (a\in\{ANSWER,RETRIEVE,REVISE,ABSTAIN\}) to minimize expected task loss plus action cost. UNKNOWN is a semantic answer class; ABSTAIN is an operational refusal.

## 5. Evaluation

Brier score is (N^{-1}\sum_i(\hat\eta_i-t_i)^2). Fixed-bin ECE is \(\sum_b |I_b|N^{-1}|\mathrm{acc}(I_b)-\mathrm{conf}(I_b)|\). At threshold \(\tau\), coverage is (N^{-1}\sum_i\mathbf1[\hat\eta_i\ge\tau]), and selective risk is the mean loss over covered instances. AURC integrates risk over coverage. Definitions, binning, and zero-coverage behavior are frozen before final testing.

## Phase V action-value extension

Let `F(x,e) = (ŷ,z)` be the object-level process for proposition `x` and visible evidence `e`. The label score `max_k softmax(z)_k` accompanies the candidate `ŷ`. Define `Y = 1[ŷ=y*]`. An internal monitor `M(z,ŷ)` and a monitor using independent external evidence `M(z,ŷ,v)` estimate `P(Y=1 | observable state)`. Discrimination measures ranking and calibration requires `E[Y | M=p]=p` on the target population. A well-calibrated constant can have zero ranking value.

Let the permissible state be `S=(x,e,ŷ,M,v,b)` with budget `b` and visible-evidence verifier output `v`. Retrieval changes the evidence, revision reuses visible evidence and the candidate, and abstention terminates without a label. Denote by `Y_a` the indicator of correctness following action `a`. Recoverability `P(retrieving relevant evidence | S)` is distinct from `P(Y_retrieve=1 | S)`. A relevant hit may fail to repair an answer. Revision gain decomposes as `E[Y_revise - Y_answer | S] = P(0→1 | S) - P(1→0 | S)`.

For any answering action, the replay estimates `Q(S,a)=2 E[Y_a | S] - 1 - c_a - λ_t E[tokens_a | S] - λ_l E[seconds_a | S]`. Abstention has value `-c_abstain`. The controller selects the feasible action of maximum estimated value. This is a single-action replay. Training fits the separate conditional components from realized outcomes. Labels enter only the training targets and evaluation scorer. Deployment cannot observe the counterfactual action outcomes.

**Proposition.** Better probability calibration for ANSWER alone provides no general guarantee of higher decision utility. Consider two equally frequent states with `P(Y_answer=1 | S)=0.5`. In one state relevant evidence raises correctness to 1, while retrieval leaves correctness at 0.5 in the other. With retrieval cost 0.1 and reward ±1, the first state gains 0.9 in expected utility and the second loses 0.1. A score of 0.5 is calibrated in both states. A policy that sees only this score retrieves in both states or neither, and a policy that sees recoverability can retrieve selectively. The proposition assumes comparable budgets and known rewards. If ANSWER and ABSTAIN are the only options and a richer observation improves the conditional decision value, a Bayes-optimal rule can exploit it. Better observed Brier score alone does not establish the richer-information assumption or an improved policy.

For a fixed held-out case with first-order result, evidence and replay outcomes fixed, define a sensitivity contrast `1[π(S,M)≠π(S,m')]` and a usefulness contrast `U(π(S,M))-U(π(S,m'))`. Preserve monitor compute for intact, shuffled, constant and perturbed review signals. A removal that refits the regulator and avoids a forward pass estimates a separate design contrast. Shuffling treats scores as exchangeable across cases and can create combinations absent in normal inference. Its average describes intervention behavior within this cohort.

## Phase VI value of information and specialization

Let `Z` be visible evidence and `P=P(Y_answer=1|Z)`. The best population Brier predictor for the ANSWER outcome is `P` by the decomposition `E[(Y_answer-q)^2|Z]=Var(Y_answer|Z)+(P-q)^2`. Two states can share `P` and have different vectors `(Q(s,ANSWER),Q(s,RETRIEVE),Q(s,REVISE),Q(s,ABSTAIN))`. A statistic of `Z` suffices for optimal control when it preserves a feasible maximizer of the action-value vector on each state with that statistic. Preservation of one coordinate of the vector provides no such guarantee.

If a richer observation enlarges the available information from `F` to `G`, the best attainable expected utility under an identical action set and identical cost schedule is weakly higher. This follows because every `F`-measurable policy is also `G`-measurable. The statement assumes optimal decision rules, stationary action values and no added acquisition cost. A fitted policy can miss the optimum. Review computation can change the feasible action set under a fixed token envelope and consume resources that would otherwise purchase retrieval or revision. The realized benefit of the review signal must exceed its acquisition cost.

Define the behavioral specialization interaction `D=(A_R(F_R)-A_R(F_M))-(A_M(F_R)-A_M(F_M))`, pairing both evaluations on the same theory. Here `A_R` measures first-order accuracy, `A_M` measures correctness assessment on the same frozen candidates, and `F_R,F_M` index the training objectives. Positive `D` measures differential task performance. Component separability requires other interventions. For uncertainty, resample whole theories and training seeds as crossed units, retaining the pair of outcomes within each resampled unit.
