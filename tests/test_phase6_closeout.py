import hashlib

import pytest

from scripts.phase6_closeout import eligible
from scripts.phase6_inventory import audit, protocol_hash


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def test_common_coverage_remains_stable_with_reversed_input_order():
    cases = [{"example_id": str(i), "mode": i % 8} for i in range(96)]
    observed = {str(i): {"p": [.7, .2, .1]} for i in range(96)}
    first = eligible(cases, observed)
    assert first == eligible(list(reversed(cases)), observed)
    assert len(first) == len({r["example_id"] for r in first}) == 76


def test_metadata_inventory_rejects_template_overlap_even_with_distinct_samples():
    cases = [{"sample": digest(f"s{i}"), "theory": digest(f"t{i}"),
              "template": digest(f"f{i // 8}"), "normalized_instance": digest(f"n{i}")}
             for i in range(960)]
    receipt = {
        "dataset_release": "test fixture", "normalization_version": "fixture-v1",
        "sealed_dataset_sha256": digest("dataset"), "sealed_manifest_sha256": digest("fixture"),
        "protocol_sha256": protocol_hash(),
        "exclusion_sha256": digest("others"), "exclusion_partitions": [
            "training", "calibration", "development", "rehearsal",
        ], "independent_custodian": "fixture", "structural_audit": True, "near_duplicate_audit": True,
        "cases": cases,
    }
    excluded = {k: digest(f"prior-{k}") for k in cases[0]}
    inventory = {split: [excluded] for split in receipt["exclusion_partitions"]}
    assert audit(receipt, inventory)["structural_families"] == 120
    with pytest.raises(ValueError, match="every exposed partition"):
        audit(receipt, {"training": [excluded]})
    with pytest.raises(ValueError, match="template overlap"):
        audit(receipt, dict(inventory, rehearsal=[dict(excluded, template=cases[0]["template"])]))
