"""Check only a custodian's opaque metadata receipt. Never load a sealed dataset."""
import argparse
import re
from collections import Counter
from pathlib import Path

from scripts.phase6_closeout import RESULTS, load, protocol_hash, save
from scripts.train_qlora import file_hash

METADATA = Path("data/processed/confirmatory_metadata")
FINGERPRINTS = {"sample", "theory", "template", "normalized_instance"}
SOURCES = {"training", "calibration", "development", "rehearsal"}
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


def audit(receipt, exclusions):
    expected = {"dataset_release", "normalization_version", "sealed_dataset_sha256", "sealed_manifest_sha256",
                "protocol_sha256",
                "exclusion_sha256", "exclusion_partitions", "independent_custodian", "structural_audit",
                "near_duplicate_audit", "cases"}
    if set(receipt) != expected or receipt["protocol_sha256"] != protocol_hash():
        raise ValueError("Unexpected inventory schema or protocol")
    if not all(isinstance(receipt[k], str) and receipt[k].strip() for k in (
        "dataset_release", "normalization_version", "independent_custodian"
    )):
        raise ValueError("Missing custodian or provenance")
    if (set(receipt["exclusion_partitions"]) != SOURCES
        or receipt["structural_audit"] is not True or receipt["near_duplicate_audit"] is not True
        or any(not HEX_DIGEST.fullmatch(receipt[k]) for k in
               ("sealed_dataset_sha256", "sealed_manifest_sha256", "exclusion_sha256"))):
        raise ValueError("Missing attested independence, deduplication or manifest binding")
    if not isinstance(exclusions, dict) or set(exclusions) != SOURCES or any(
        not isinstance(rows, list) or not rows for rows in exclusions.values()
    ):
        raise ValueError("Exclusion inventory must enumerate every exposed partition")
    rows = receipt["cases"]
    for row in [*rows, *(row for group in exclusions.values() for row in group)]:
        if set(row) != FINGERPRINTS or any(not HEX_DIGEST.fullmatch(value) for value in row.values()):
            raise ValueError("Only opaque sample, theory, template and instance digests are accepted")
    overlaps = {split: {} for split in sorted(exclusions)}
    for kind in FINGERPRINTS:
        identifiers = {row[kind] for row in rows}
        if kind != "template" and len(identifiers) != len(rows):
            raise ValueError(f"Repeated {kind} fingerprint")
        for split, exposure in exclusions.items():
            overlaps[split][kind] = len(identifiers & {row[kind] for row in exposure})
            if overlaps[split][kind]:
                raise ValueError(f"Exposed-partition {kind} overlap in {split}")
    templates = Counter(row["template"] for row in rows)
    if len(rows) < 960 or len(templates) < 120 or max(templates.values()) > 8:
        raise ValueError("Inventory does not satisfy the frozen enrollment plan")
    return {"candidates": len(rows), "structural_families": len(templates),
            "maximum_family_size": max(templates.values()), "overlap_counts": overlaps,
            "sealed_dataset_sha256": receipt["sealed_dataset_sha256"],
            "sealed_manifest_sha256": receipt["sealed_manifest_sha256"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-receipt-sha256")
    args = parser.parse_args()
    receipt_path = METADATA / "receipt.json"
    exclusion_path = METADATA / "exclusions.json"
    report = {
        "run_id": "phase6-metadata-only-inventory", "protocol_sha256": protocol_hash(), "test_opened": False,
        "planned_candidates": 960, "planned_families": 120, "maximum_family_size": 8,
        "planned_target_coverage": .8, "planned_effective_covered_count": round(960 * .8 / 1.7, 1),
        "inventory": None, "status": "blocked",
    }
    if receipt_path.is_file() and exclusion_path.is_file() and args.expected_receipt_sha256:
        digest = file_hash(receipt_path)
        if digest != args.expected_receipt_sha256:
            raise ValueError("Receipt digest differs from independently supplied digest")
        receipt = load(receipt_path)
        if file_hash(exclusion_path) != receipt["exclusion_sha256"]:
            raise ValueError("Exclusion inventory digest differs")
        report.update(inventory=audit(receipt, load(exclusion_path)), status="metadata checks passed",
                      receipt_sha256=digest)
    else:
        report["blocker"] = "Independent opaque receipt, exposure inventory and out-of-band receipt hash required"
        report["files_present"] = {"receipt": receipt_path.is_file(), "exclusions": exclusion_path.is_file()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    save(RESULTS / "closeout_inventory.json", report)
    print(report["status"])


if __name__ == "__main__":
    main()
