# Phase V reproduction and continuity

The baseline is commit `fcd72d9` on `research/development`. The exact-source Qwen checksum, stored 432-candidate hash, sanitized prompt inventory, Phase IV replay and all five Phase IV/V adapters passed the local verification script. The 26-test suite passed before Phase VI's two focused regression tests were added. The Phase V adapters each record 24 optimizer steps, 224 updated parameter tensors and zero save/reload probe drift. The original labels and recorded metrics remain preserved as development evidence.

| Phase V reference | Frozen | FT01-V2 | FT02-V2 | FT03 |
| --- | ---: | ---: | ---: | ---: |
| First-order reasoning correct /144 | 62 | 103 | 85 | 100 |
| Shared-candidate review correct /144 | 62 | 83 | 107 | 108 |

The Phase V exact-source trajectory archive reports 20/24 for retrieval-first, 18/24 for the action-value policy and 9/24 for each legacy policy. The Phase VI integrity check independently rebuilt those action choices from the saved policy estimators and the same observable states and reproduced all four counts. Reproduction uses the ordinary train, calibration and development streams. The old confirmatory partition has no role in candidate collection, verifier remediation or inference scoring.

An independent GPU rerun of all four historical E09 conditions recovered the two rows of counts exactly. It bound the original adapter hashes and used the sanitized prompt inventory and separately projected frozen candidate answers. [Paired reproduction metrics](../../results/phase6/paired_development.json)

Independent GPU inference also reproduced every frozen candidate and every recorded class probability across the full 432-theory cohort. It used the original prompt order, batch size eight and the exact official NF4 base. Scoring took 36.7 seconds excluding model load, with 1.29 GiB of peak allocated GPU memory. [Full-cohort rerun](../../results/phase6/phase5_reproduction.json)

The original E09 free-generation diagnostic used a 12-case label-stratified subsample. Phase VI uses a separately specified deterministic 24-case subsequence for its formatting diagnostic. These two generation counts address the same capability using different samples. The constrained reasoning and review comparisons retain the original 144 theories and prompt construction.

[Phase V data and results](../../results/phase5) · [Independent verifier audit](phase6_leakage_incident.md)
