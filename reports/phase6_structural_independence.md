# Phase VI structural independence and enrollment feasibility

The exact source audit had already established 100,450 reserved ProofWriter locators, 12,143 exact theory hashes and no exact overlap in the checked exposed records. That audit was left intact. V1 specifies 960 cases, at least 120 independent structural families and at most eight cases per family. It does not specify how to group variants involving polarity, distractors, evidence access, or near-isomorphic inference structures. An existing draft explicitly calls for an independently registered near-duplicate rule. Choosing one after viewing the reserved structures would undermine the intended separation.

## Development evidence

The prototype converts facts, inference rules and queries into a typed incidence graph. The canonical representation is identical under entity and predicate renaming, scoped variable renaming, and changes in fact, rule and antecedent order. It preserves repeated arguments, direction-sensitive binary slots, unary versus binary arity, conjunction structure, explicit negation, query role and rule topology. Exact equality is equality of canonical graph encodings for the supported grammar. It does not establish logical equivalence under other rewrites. A digest registry compares encodings to guard against collisions. A resource limit yields an error rather than an approximate identifier. No annotated proof depth is used. [Prototype results](../results/phase6/structural_prototype.json)

| Exposed fixture | Checked | Distinct exact graph forms |
| --- | ---: | ---: |
| Constructed training | 144 | 12 |
| Constructed development | 96 | 12 |
| Live development rehearsal | 96 | 12 |
| Independently authored unit rehearsal | 8 | 8 |
| ProofWriter train fixtures | 40 | 40 |
| ProofWriter dev fixtures | 40 | 40 |

The live rehearsal reused the same 12 graph forms as constructed development. This is expected and makes it ineligible as an additional independent sample. The graph counts are fixture diagnostics. Distinct hashes establish a difference under the chosen encoding. They cannot establish independently sampled families or independence of errors. Two runs with different Python hash seeds produced identical report bytes. The report pins the prototype and fixture-runner SHA-256. No reserved structural data, questions, labels, proofs or model outputs were accessed during this work.

## Feasibility and decision

No reserved structural-family count or eligible case count is available. Neither insufficiency nor adequacy of the existing pool has been established. No cases were selected, no custodian identity was invented, and no final execution manifest was created. Authorizing metadata processing does not settle the equivalence rule or provide custody. Approve the prospective supplement and register an appropriately isolated custody process before the first reserved structural audit. [Draft supplement](../docs/research_protocol/phase6_structural_amendment_draft.md)

| Option if enrollment fails | Feasibility and consequence |
| --- | --- |
| A · Independently generated synthetic cohort | Can reserve genuinely new inference topologies and control retrieval opportunities. Requires independent family-first authorship, held-back randomness, exact and near-overlap review, and approval of dataset substitution. |
| B · Separate external benchmark | Could improve cross-source transfer evidence. Must independently supply the intervention setting, compatible truth semantics, licensing, custody and sufficient structural coverage. A benchmark containing only static questions changes the action comparison. |
| C · Revise the sample or cluster requirement | Requires prospective design sensitivity with plausible discordance and intrafamily dependence and a new justification of power or precision. A smaller design would need an approved amendment and could support narrower conclusions. |
| D · Remain a development study | Preserves the real training and negative control findings without confirmatory claims. The supervisor meeting can use these findings independently of enrollment. |

Run from the repository root to reproduce the development check.

~~~powershell
$env:PYTHONPATH='src'
python -m scripts.phase6_structure_development
python -m pytest -q tests/test_phase6_structure.py
~~~
