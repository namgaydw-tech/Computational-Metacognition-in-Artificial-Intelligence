# ProofWriter V2020.12.3 dataset audit

## Acquisition and provenance

The official archive linked by the ProofWriter paper was downloaded from AI2:

`https://aristo-data-public.s3-us-west-2.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip`

Archive size: 214,185,889 bytes. SHA-256: `bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26`. The ZIP contains 132 entries and no absolute or parent-traversal paths. Release identifier is V2020.12.3. The archive does not include a LICENSE file; secondary dataset documentation traces it to RuleTaker's Apache-2.0 licensing. Redistribution remains gated on direct license confirmation. The research repository ignores all raw data.

## Scope

The primary audit covers OWA `meta-{train,dev,test}.jsonl` in `depth-{0,1,2,3,5}` only. Stage, extended, natural-language and birds/electricity variants are excluded from these totals.

| Measure | Observed value |
|---|---:|
| Theories | 60,636 |
| Questions | 500,090 |
| True | 136,215 |
| False | 136,215 |
| Unknown | 227,660 |
| Questions containing explicit “not” | 250,058 |
| Exact normalized theory+question duplicates | 0 |
| Train/dev theory-hash overlap | 0 |
| Train/test theory-hash overlap | 0 |
| Dev/test theory-hash overlap | 0 |

Question-depth counts are 261,084 at 0; 134,054 at 1; 55,603 at 2; 28,134 at 3; 11,144 at 4; 9,947 at 5; 107 at 6; 16 at 7; and 1 at 8. Directory depth is a generation partition, while individual `QDep` may exceed that name in a small number of cases; analyses must use the recorded question depth rather than infer it from the directory.

## Splits and information barriers

Official dev becomes internal development and official test becomes held-out test. Official train is deterministically divided by theory hash into monitor training and calibration (80/20 expected). Locator manifests contain file/line/question IDs but no labels or proofs. Separate evaluation-label files contain gold answers/proofs and must not be supplied to inference. This structure prevents a controller or verifier from reading gold labels while retaining auditable evaluation.

## Schema validation

The real release represents each theory as natural-language text plus structured `triples`, `rules`, and multiple questions. Each question includes natural language, answer, depth, strategy, a logical representation, and proof information when available. The ingestion pipeline was executed against the full depth-0 dev file and recognized all three OWA labels.

## Interpretive cautions

UNKNOWN is a semantic result: neither query nor explicit complement is derivable under available OWA evidence. It is not ABSTAIN, which is a controller action. ProofWriter does not primarily model inconsistent theories; the project's synthetic dataset separately evaluates `CONFLICT`. Pretrained-model contamination cannot be excluded because the release predates Qwen2.5.

The machine-readable complete file and per-file SHA-256 values are in `results/data_audit/proofwriter_v2020_12_3.json`.
