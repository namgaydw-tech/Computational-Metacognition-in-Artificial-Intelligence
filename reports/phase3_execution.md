# Phase III supervisor report

The research tests whether an artificial reasoner can estimate the reliability of its own judgments and use that estimate to act under a fixed budget. On this development pilot, calibration improved confidence reliability, the internal monitors gave little additional discrimination, and the calibrated policies deferred on every controlled evidence case. External verification accounted for the strongest apparent improvement under the selected evidence conditions.

## Proposal and recovery

The nine-slide transcription is reconciled in the [proposal report](../docs/research_protocol/proposal_reconciliation.md). Direct PPTX inspection remains open. Phase II's three commits and 19-test check were reproduced at the start of Phase III. The original run resumed from 212 paired records with one timeout. It reached 213 after recovering the missing case. A stricter audit found five synthetic calibration records from a Phase II theory. The analysis cohort reuses 208 records and replaces those five without changing the collection seed, model, prompt or partition counts.

The analysis cohort contains 195 ProofWriter and 18 synthetic cases from 41 theories, with 71 cases per label. Split sizes are 126 training, 51 calibration and 36 development. Each row has two genuine sampled agreement calls. The audit joined separately stored targets by sample ID, checked unique keys, theory and normalized-context disjointness across partitions, recomputed the prompts and compared raw and normalized probabilities with the recorded log probabilities. The final confirmatory partition remained sealed. Legacy logs retain a gold-derived completeness annotation that was outside the model prompt. Fitting uses a newly derived allowlist that excludes this field, gold proof depth and the other evidence annotations. Raw records remain local.

## Learned correctness models

The table uses 36 development cases, with 22 correct and 14 incorrect first-order predictions. Training and calibration contain both correctness classes.

| Configuration | AUROC | AUPRC | Brier | ECE (10 bins) |
|---|---:|---:|---:|---:|
| MC01 maximum confidence | .617 | .746 | .264 | .202 |
| MC02 calibrated confidence | .617 | .746 | .235 | .027 |
| MC03 internal logistic | .614 | .754 | .258 | .226 |
| MC04 internal MLP | .627 | .756 | .265 | .225 |
| MC05 verifier-only | 1.000 | 1.000 | .001 | .027 |
| MC06 combined logistic | 1.000 | 1.000 | .001 | .031 |

The training outputs include five checksummed and reload-tested fitted objects, risk–coverage data, theory-clustered AUROC intervals, development reliability and training-theory learning curves. The internal curves do not show stable improvement over the confidence baseline. Some MLP fits reached their iteration limit. A stronger comparison requires more independent theory structures, improved convergence checks and a cohort sampled independently of verifier agreement. The original collector required agreement before accepting ProofWriter rows, and synthetic gold shares the verifier semantics. For all collected rows, verifier agreement therefore closely determines the supervised target. The resulting MC05/MC06 ceiling cannot identify the verifier's reliability on a cohort drawn independently.

## Unknown predictions

Q4_K_M emitted Unknown for 23 of 213 cases. It identified 15 of 71 true Unknowns (21.1% recall). It labeled 50 Unknowns False and six True. It emitted no Unknown on the 108 questions with explicit negation, including 35 gold Unknowns. There were zero disagreements between the parsed candidate and the argmax of the normalized canonical label token probabilities. These observations are confined to the frozen prompt order and this quantization. The ProofWriter strata use release depth folders, which differ from individual derivation depth. Prompt order, exact-weight versus quantized decoding, and model contamination remain possible explanations. The design cannot infer epistemic overconfidence from the label frequencies alone.

## Reasoning and action pilots

On the same 36 development cases, direct Qwen reached 61.1% accuracy, self-critique 47.2%, repeated-vote replay 58.3%, and verifier-only 100% under the selection condition above. Self-critique corrected one error and introduced six. Its paired theory-bootstrap accuracy delta versus direct was about −26.7 to 0 percentage points. These are preliminary intervals. Direct inference averaged 164.8 counted input plus output tokens and 0.227 seconds of recorded Ollama time. The critique added 192.1 tokens and 0.432 seconds on average. The vote uses two saved sampled calls plus the direct candidate. Historical sampled-call telemetry is incomplete, and the critique and vote call budgets differ.

The learned controller reproduced its simulated results and the original checkpoint hash. Its agreement with the cost oracle was 99.0% versus 55.5% for fixed thresholds. Mean regret was 0.000058 versus 0.12047. Exact-feature matches across the 6,000 training, 1,500 development and 1,500 evaluation states were zero. Supervision follows a deterministic cost function of the observed state. Previous action is uninformative in that function, and sampled feature combinations can be unrealistic. The run measures approximation of the prescribed utility.

Four constructed evidence cases exercised actual Qwen responses, a fixed BM25 premise bank with two hits and two misses, symbolic verification, and at most one retrieval and one revision per policy. Both calibrated fixed (E05) and learned (E08) policies abstained on all four cases. The calibration ablation answered three correctly and abstained once in the intervention run. A low-probability intervention led to four revisions and four abstentions. A high-probability intervention led to four answers, three correct. This establishes local causal sensitivity of the threshold policy and illustrates why coverage alone can reward unsafe thresholds. It does not estimate policy improvement on the target distribution. The retrieval tests used a constructed premise bank and the original E01–E06 initial comparison used the Q4_K_M contingency. A fully compute-matched evaluation on sealed theories remains outstanding.

## Environment and reproducibility

Windows driver 617.48 and PyTorch 2.14.1+cu130 in the isolated Python 3.13 environment detected the RTX 4050 Laptop GPU. FP16 autocast and bitsandbytes 0.49.2 NF4 forward/backward checks passed, with approximately 5.33 GB free at the start of the smoke test and 17.1 MB peak PyTorch allocation for the small test. Transformers 4.57.6, PEFT 0.18.1 and Accelerate 1.12.0 imported. The smoke emitted a Triton availability notice and a bitsandbytes deprecation warning. The system Python retains CPU PyTorch 2.15.0. The quantized Ollama model was independently SHA-256 verified as `183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4`.

The pinned exact-model revision is `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Hugging Face metadata lists 3,087,467,144 bytes and SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. The Hub transfer stalled. A direct HTTPS download retained 12,767,501 bytes in 45 seconds and resumed to 17,474,008 bytes after another 20 seconds. The estimated transfer duration is several hours. A background transfer was started from the verified partial path and finalization checks length and SHA-256. FT01 and FT02 local training inputs were prepared separately. QLoRA and E09–E10 remain pending until exact-weight acquisition completes. No adapter loss or QLoRA outcome is reported.

The aggregate run artifacts are in [phase3_summary](../results/phase3_summary). The [monitor metrics](../results/phase3_monitors/metrics.json) include AUROC intervals and training warnings. The [reliability diagram](../results/phase3_monitors/reliability_diagram.png) and [learning curves](../results/phase3_monitors/learning_curves.png) cover development only.

A local FT01/FT02 runner is waiting on the downloader. It checks the model hash and reruns the hardware smoke test before starting training. Log files remain under the ignored model cache. Completion requires separately inspecting the resulting adapters, losses and memory measurements.

See the [reproduction commands](../docs/research_protocol/phase3_reproduction.md), [philosophical argument](../docs/philosophical_foundations/phase3_argument.md) and [decision log](../docs/decision_log/0002-phase3-recovery.md).
