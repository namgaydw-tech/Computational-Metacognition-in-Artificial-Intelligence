# System architecture

The object layer produces a candidate and observable distribution. The meta layer computes uncertainty and consistency, optionally receives bounded symbolic-verification and retrieval status, estimates correctness, then selects an action. Retrieval can change accessible evidence; revision can invoke the frozen reasoner again; both consume budget. The terminal outputs are ANSWER or ABSTAIN, with UNKNOWN remaining a valid semantic answer.

Data contracts prohibit gold labels, gold proofs, and future evidence from entering inference. Each component emits provenance and cost metadata. The verifier uses paraconsistent four-way status internally. The controller receives only explicitly permitted summaries.

