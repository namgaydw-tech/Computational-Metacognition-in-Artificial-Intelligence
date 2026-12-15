# Mathematical formulation draft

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

