# Phase VII technical evidence for the supervisor

## Evidence and units

| Measure | Observation | Basis |
| --- | --- | --- |
| Seeded training | Nine Phase VI adapters, three seeds per objective and 24 optimizer steps each. Fourteen adapters across the saved Phase IV–VI history. | [Run registry](../results/phase6/run_registry.json) |
| Relative specialization | +19.0 percentage points, exploratory crossed bootstrap 95% interval 5.8–32.0. Review-only 75.0% fixed-candidate accuracy versus 60.0% reasoning-only. | [Paired data](../results/phase6/paired_development.json) |
| Threshold failure | Two joint seeds always said Correct at the fixed threshold despite some ranking ability. Shared-candidate majority baseline was 56.9%. | [Seed and metric analysis](../docs/research_protocol/phase6_development_results.md) |
| Main 96-case development replay | Integrated 64; score-free 64; matched seeded repetition 56; unconditional revision 73. Integrated and seeded repetition used 25,984 optional padded positions and 116 optional case-forwards. Score-free used 3,360 positions. | [Regulation aggregate](../results/phase6/regulation.json) |
| Full-range signal intervention | Constant .5 changed 14 choices with 64 correct. Inversion changed 56 with 60 correct. The within-stratum shuffle's mean utility .284 was close to intact .283. | [Regulation analysis](../docs/research_protocol/phase6_development_results.md) |
| Live common-coverage rehearsal | 27 vs 32 errors on the same 76 cases. Matched 95 optional forwards and 21,280 padded positions per arm. Four-family exact p=.125. Optional unpadded tokens were 15,097 vs 13,491. | [Live output](../results/phase6/closeout_live.json) |
| Fault handling | One masked result in each arm increased its errors by one without removing a case. Checkpoint resumed after 12. | [Fault rehearsal](../results/phase6/closeout_faults.json) · [Integrity](../results/phase6/closeout_integrity.json) |
| Confirmatory custody | Approved family rules under v1.1. No registered certified raw input adapter, custodial mount, structural enrollment or execution manifest. | [Custody gate](../results/phase6/custody_gate_v1_1.json) |

In the matched main replay, unpadded inputs were 18,433 versus 16,407 and symbolic/search work differed. Full coverage in that replay is distinct from 76-case eligibility in the live rehearsal. Accuracy is descriptive on constructed development tasks. The equal observed count for integrated and score-free is not a test of population equivalence. The sealed primary protocol is unchanged.

## Reproduce without training or reserve access

Run from the repository root. The verification commands read existing development records and approved checksum metadata. The fixture handoff uses invented opaque IDs. It does not qualify custody.

~~~powershell
$env:PYTHONPATH='src'
python -m pytest -q
python -m ruff check .
python -m compileall -q src scripts tests
python -m scripts.phase6_leakage_audit
python -m scripts.verify_phase5_artifacts
python -m scripts.phase6_verify --require-all
python -m scripts.phase6_closeout_verify
$fixture = Join-Path $env:TEMP ("iit-opaque-" + [guid]::NewGuid() + ".json")
python -m scripts.phase7_opaque_handoff --fixture --output $fixture
Get-FileHash -Algorithm SHA256 $fixture
git diff --check
~~~

The registry writer's historical Phase VI variable-shadowing defect affected the serialized protocol hash field only. Regeneration preserves the rest of the registry and uses the independently checked frozen digest.

The two-page summary is reproducible with the optional ReportLab dependency and the command **python -m scripts.render_phase7_summary**. The generated A4 pages were rendered and visually checked.
