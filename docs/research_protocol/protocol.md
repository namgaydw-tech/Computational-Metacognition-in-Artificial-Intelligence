# Preregistered research protocol (draft v0.1)

## 1. Questions and hypotheses

- **H1 monitoring:** calibrated meta-models predict candidate correctness above raw maximum class confidence on held-out theories.
- **H2 regulation:** adaptive regulation reduces error at matched coverage and cost relative to direct and compute-matched baselines.
- **H3 verification dependence:** removing verifier features reduces monitor performance; if it collapses, the system is better explained as learned verifier imitation than self-monitoring.
- **H4 generalization:** gains attenuate but remain measurable under held-out rule templates and evidence perturbations.
- **H5 revision risk:** revision corrects some errors but introduces others; net benefit depends on calibrated selection.

These are empirical hypotheses, not assumed findings.

## 2. Data

Primary data are ProofWriter and an original synthetic open-world dataset. Synthetic splits are assigned at the theory/template level using a seeded hash: train 60%, calibration 15%, development 15%, final test 10%. Exact and normalized-text hashes are audited; near duplicates are checked with token-set similarity. Labels are produced by the symbolic engine and include proof traces only for dataset audit/evaluation. Test labels are not provided to reasoners, monitors, controllers, retrieval, or verifiers during inference.

Pilot size is determined for pipeline validation, not statistical claims. Full sizes will follow throughput profiling and theory-clustered learning curves.

## 3. Contradiction semantics

For literal `p`, compute reachability of `p` and explicit complement `¬p`. Status is TRUE if only `p` is reachable, FALSE if only `¬p` is reachable, UNKNOWN if neither is reachable, and CONFLICT if both are reachable. CONFLICT is never silently collapsed into TRUE/FALSE/UNKNOWN. Experiments may report a separately preregistered three-class projection only for dataset compatibility.

## 4. Information barriers

The inference packet contains the question, permitted evidence, facts/rules, model outputs, observable token probabilities, and budget state. It excludes gold labels, gold proofs, future retrieval results, and evaluation metadata. Retrieval uses a versioned corpus built before evaluation; provenance and corpus hashes are logged.

## 5. Experimental families

- **E01:** frozen Qwen, one pass.
- **E02:** frozen Qwen self-critique and one revision.
- **E03:** repeated sampling/majority vote with reported token and invocation budget.
- **E04:** verifier output without adaptive calibrated regulation.
- **E05:** monitor + verifier + bounded BM25 retrieval + fixed calibrated policy.
- **E06:** remove calibration, verification, retrieval, monitoring, or revision one at a time.
- **E07–E10 extensions:** trained monitor, trained controller, QLoRA SLM, and validated integration. Factorial comparisons isolate each component.

All methods use identical instances and prompts. Where compute cannot be exactly matched, invocations, tokens, latency, and hardware counters are reported.

## 6. Outcomes

Primary: paired difference in error at matched coverage and a prespecified cost tolerance. Secondary: macro-F1; per-class metrics; AUROC/AUPRC for error prediction; Brier score; ECE with fixed bins plus adaptive-bin sensitivity; risk–coverage/AURC; unsupported-answer rate; action frequencies; corrected and introduced errors; latency, calls, tokens, peak memory, and parameter counts.

Confidence intervals use paired bootstrap resampling of theory clusters with multiple seeds. Paired tests and effect sizes are selected before unsealing final test. Multiple secondary comparisons are labeled exploratory or adjusted.

## 7. Freeze procedure

Prompts, thresholds, retry limits, retrieval budget, cost weights, seeds, metric code, and primary contrasts are selected on train/calibration/development only. A signed configuration hash marks the freeze. Final-test failures are reported and fixed only in a new protocol version, never retroactively hidden.

## 8. Interpretation

Causal evidence for functional metacognition requires (a) a distinct meta-state about object-level reliability, (b) sensitivity to correctness beyond superficial shortcuts, and (c) interventions on that state changing regulation. Behavioral gains alone underdetermine the mechanism. No result licenses claims of consciousness.

