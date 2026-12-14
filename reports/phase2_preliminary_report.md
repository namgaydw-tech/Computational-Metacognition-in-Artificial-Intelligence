# Phase II preliminary execution report

## Scope and status

This phase executed real dataset validation and a real frozen-model contingency pilot. It did not complete the exact Hugging Face precision baseline, a trained monitor, or E01–E07 comparisons. No statistical significance or final scientific claim is asserted.

## Dataset

ProofWriter V2020.12.3 was acquired from AI2, hash-verified, safely extracted, and audited. The primary OWA subset contains 60,636 theories and 500,090 questions. Official split theory hashes are disjoint. Detailed counts and file hashes are recorded separately.

The independent forward chainer was extended to ProofWriter's structured unary/binary relations, explicit negative antecedents, constants, and multiple variables. It agreed with gold on a diagnostic sample of 580 real questions across depths 0/1/2/3/5. This is a validation sample, not a proof of complete parser coverage.

## Model and probability method

The executed model is the locally installed frozen Ollama artifact `qwen2.5:1.5b-instruct-q4_K_M`, blob `sha256-183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4`, Apache-2.0. It is a Q4_K_M quantization of Qwen2.5-1.5B-Instruct and therefore a contingency configuration, not the exact Hugging Face baseline.

Ollama 0.40.22 returned first-token log probabilities with top-20 alternatives. For this tokenizer, `True`, `False`, and `Unknown` each appeared as a complete single token. Raw probabilities are exponentiated log probabilities; normalized class probabilities divide their sum across exactly these three labels. The generated response remains separately recorded. Each item also has three temperature-0.7 samples for agreement.

## Sample and budgets

The pilot used nine ProofWriter dev questions stratified by directory depth 0/2/5 and gold class, plus four synthetic cases spanning true/false/unknown/conflict. The same exact direct prompt was used for candidate scoring and sampling. Each example used one deterministic call plus three sample calls. Total elapsed wall time was 128.28 seconds. Observed whole-GPU allocated memory after calls ranged from 1,469 to 1,473 MiB; this is not a precise process peak measurement.

## Preliminary results

Excluding the synthetic conflict case, accuracy was 0.5833 and macro-F1 0.4908 on 12 cases. Candidate-correctness Brier score was 0.3056 and five-bin ECE 0.3844. Correctness discrimination was AUROC 0.7714 and AUPRC 0.8909, but these values are unstable with only seven correct and five incorrect cases. The model produced only `True` or `False`, never `Unknown`, which is an important failure pattern for later analysis.

## Leakage audit

`inference.jsonl` has 13 rows and contains no `gold` or `ground_truth` key. `evaluation_labels.jsonl` stores gold separately. All normalized label distributions sum to one within numerical tolerance. The monitor-feature file contains six incorrect and seven correct rows (including conflict); this is a genuine dataset from actual model outputs but is too small for defensible theory-disjoint monitor training.

## Blocks and non-results

- The nine-slide presentation is still absent from the attachment store.
- The active Python has CPU-only PyTorch. The NVIDIA GPU is available to Ollama but not PyTorch.
- The exact Hugging Face snapshot attempt stalled unauthenticated at the model-weight transfer; only tokenizer/config files and a partial download exist. It was stopped without claiming completion.
- E02–E05 and E07 were not executed. The 13-row monitor dataset is not used to report a trained scientific monitor.
- Exact peak GPU memory, calibrated thresholds, and statistical confidence intervals remain pending.

## Next gates

Obtain the actual PPT; install Python 3.11 and a compatible CUDA PyTorch stack in an isolated environment; authenticate or otherwise complete the verified Hugging Face snapshot; run a larger theory-disjoint candidate collection; fit calibration on calibration-only outputs; then freeze E01–E05 budgets and thresholds before held-out evaluation.
