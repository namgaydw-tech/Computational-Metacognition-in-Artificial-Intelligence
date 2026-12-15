# Original nine-slide proposal reconciliation

## Phase III reconciliation using the researcher's transcription

The resume brief supplies the nine-slide transcription dated 8 December 2026. The table uses that transcription. Direct inspection of the original PPTX remains unavailable.

| Slide | Requirement | Implementation and open issue |
|---|---|---|
| 1 | Research identity | Charter and supervisor report identify the same project |
| 2 | Evaluate reliability and choose when to answer, retrieve, revise or defer | Charter preserves the question and treats improvement as a hypothesis |
| 3 | Frozen Qwen, rationale, independent monitoring and verification, BM25 and four bounded actions | Frozen reasoner, threshold controller and BM25 are implemented. A logged label or revision is distinct from a faithful rationale |
| 4 | Probabilities, entropy, agreement, calibration and correctness estimates | Scoring, calibration and MC01–MC06 are implemented. Final thresholds and budgets require a frozen confirmatory configuration |
| 5 | Pylyshyn, Piccinini, Chalmers and Van Gelder, with external correction distinguished | Primary-source analysis and Phase III argument connect each position to a limited empirical claim |
| 6 | ProofWriter OWA, synthetic novel rules and optional FEVER | ProofWriter and synthetic data are used in the pilot. Novel template evaluation and optional FEVER remain open |
| 7 | E01–E06, cost and coverage, paired uncertainty and held-out validation | Original family is retained. Development pilots do not satisfy the final matched-cost and multiple-seed design |
| 8 | Four-week sequence from theory to synthesis | Progress tracker follows the workstreams. Completion depends on evidence |
| 9 | Four philosophical references, ProofWriter, FEVER and Qwen | Primary bibliography plus [FEVER](https://aclanthology.org/N18-1074/) and the [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Full Pylyshyn access remains limited |

E07–E10 remain training extensions.

## Access verification

Phase II stated that the presentation was attached. Inspection of `C:/Users/Dell/.codex/attachments/faaea595-6651-467a-9df8-c4e4d5868435/` found only `Pasted text.txt` (8,514 bytes). A recursive search of the attachment store found no `.ppt`, `.pptx`, or `.pdf`. The repository also contains no presentation. Slide contents therefore cannot be truthfully reconstructed or marked reconciled.

## Provisional requirement-level reconciliation

The Phase II text reconfirms the following invariants already present in the charter/protocol:

| Invariant | Existing artifact | Deviation/action |
|---|---|---|
| Frozen Qwen2.5-1.5B-Instruct | protocol E01–E06; `reasoner/qwen.py` | preserved; probability scoring strengthened for multi-token labels |
| Independent monitoring | charter and monitor features | preserved; external-feature ablations required |
| Confidence/uncertainty | mathematical formulation | preserved; distinguish class confidence from correctness probability |
| Forward chaining | verifier and four-state semantics | preserved; `CONFLICT` remains separate |
| BM25 | mathematical specification | implemented in Phase II with provenance/budgets |
| Four actions | protocol and mathematical framework | threshold controller implemented; UNKNOWN remains distinct from ABSTAIN |
| E01–E06 | protocol | preserved and unrenumbered |
| E07–E10 | proposal-vs-extensions document | remain explicitly extensions |

## Slide-by-slide table pending source access

| Slide | Source content inspected | Existing correspondence | Required correction |
|---:|---|---|---|
| 1 | unavailable | not assessable | attach original file |
| 2 | unavailable | not assessable | attach original file |
| 3 | unavailable | not assessable | attach original file |
| 4 | unavailable | not assessable | attach original file |
| 5 | unavailable | not assessable | attach original file |
| 6 | unavailable | not assessable | attach original file |
| 7 | unavailable | not assessable | attach original file |
| 8 | unavailable | not assessable | attach original file |
| 9 | unavailable | not assessable | attach original file |

This report must be replaced with evidence-based slide content once the actual file is accessible. No slide-specific methodological claim is made here.
