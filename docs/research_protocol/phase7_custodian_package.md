# Phase VII · minimal custody execution package

The wrapper accepts already-certified opaque metadata. It has no loader for reserved source, prompts, labels or inference. A successful fixture verifies matching and export format. It supplies no evidence of reserved-family diversity or custody.

| Gate | Custodian deliverable |
| --- | --- |
| Independence | Name an independent operator or attest an isolated managed environment. Record read-only source and exposure mounts, denied access to development and model artifacts, and an allow-listed export path. Exercise the denials first on an exposed fixture. |
| Input certification | Register a typed parser and verified complete parent dependency core before masking evidence. Validate alias, ordering, distractor, polarity and availability behavior on exposed fixtures. Unresolved exposed parents require covering exclusion or a halt. |
| Hash and identity | Verify v1, v1.1 and canonicalization pins. Pin source bytes, certified runner, parser and attestations before enrollment. Use a common custody-held keyed namespace across partitions. |
| Structural audit | Run signed graph canonicalization and unsigned family skeletons on certified parents inside custody. Supply six lowercase 64-hex opaque fields named sample, theory, instance, lineage, skeleton and stratum. Include nonempty training, calibration, development and rehearsal inventories. Components touching any exposure are excluded. |
| Enrollment and export | Require 960 rows, at least 120 families, no more than eight rows per family and unique theories under the pinned algorithm. Export only counts, approved opaque IDs, authenticated overlap/eligibility findings, and source and ordered manifest hashes. Independently attest provenance and accounting for uncheckable exposures. |
| Final binding | Freeze source and retrieval corpus, enrolled order and strata, base/adapter/tokenizer hashes, fitted monitor/controller artifacts, calibration, prompts, scoring, controls, budgets and missing-output handling. Verify every pin and rehearse on excluded data. Seek separate inference authorization. |

## Executable commands

Run the synthetic fixture into a new path. The fixture includes 121 artificial families with exposure removing one. It is unrelated to the reserve.

~~~powershell
$output = Join-Path $env:TEMP ("iit-phase7-fixture-" + [guid]::NewGuid() + ".json")
python -m scripts.phase7_opaque_handoff --fixture --output $output
Get-FileHash -Algorithm SHA256 $output
~~~

In custody only, assemble the vetted JSON bundle with top-level keys pool, exposures and attestation. The attestation pins dataset_sha256, exposure_sha256, parent_attestation_sha256, runner_attestation_sha256 and supplement_sha256. Compute the exposure hash over sorted keys, compact JSON and one terminal LF. Compare the whole bundle byte hash against the independently supplied receipt digest.

~~~powershell
python -m scripts.phase7_opaque_handoff --opaque-bundle vetted_opaque.json --expected-sha256 $independentReceiptDigest --output enrolled_opaque.json
Get-FileHash -Algorithm SHA256 enrolled_opaque.json
~~~

Copy only the reviewed wrapper, the two v1.1 modules and the pinned text into the restricted package. A second run at a new path must reproduce the bytes. Hash equality binds the submitted files. Custodian authentication, certified parser behavior and exposure completeness require separate evidence. Keep raw data, key and private audit trail in custody.

## Request to discuss with Prof. Lalit

> Could we designate an independent custodian, or arrange a separately managed environment, to verify parent-template provenance and structural independence under the frozen supplement? The development team needs only authenticated counts, overlap findings, opaque enrollment IDs and hashes. Running the final model evaluation would require a separate authorization once that binding is verified.

[Existing isolation handoff](phase6_custodian_handoff_v1_1.md) · [Pinned enrollment supplement](phase6_structural_supplement_v1_1.sha256.json)
