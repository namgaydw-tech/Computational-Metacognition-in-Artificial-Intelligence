"""Run frozen enrollment on a fixture or already-certified opaque data."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from scripts.phase6_family import PARTITIONS, enroll, fingerprint

SUPPLEMENT = "docs/research_protocol/phase6_structural_supplement_v1_1.md"
PIN = Path(SUPPLEMENT).with_suffix(".sha256.json")
V1 = Path("docs/research_protocol/phase6_confirmatory_protocol.md")
FIELDS = {"dataset_sha256", "exposure_sha256", "parent_attestation_sha256", "runner_attestation_sha256",
          "supplement_sha256"}


def serialize(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha(value):
    return sha256(value).hexdigest()


def verify_pins():
    pin = json.loads(PIN.read_text(encoding="utf-8"))
    if sha(V1.read_text(encoding="utf-8").encode()) != pin["frozen_v1_sha256"]:
        raise ValueError("Frozen analysis protocol differs")
    for path, expected in pin["sha256"].items():
        if sha(Path(path).read_text(encoding="utf-8").encode()) != expected:
            raise ValueError("Pinned supplement or algorithm differs")
    if pin["confirmatory_execution_authorized"]:
        raise ValueError("Unexpected inference-enabled pin")
    return pin


def fixture():
    def record(family, index):
        return {kind: sha(f"{kind}:{value}".encode()) for kind, value in (
            ("sample", index), ("theory", index), ("instance", index), ("lineage", family),
            ("skeleton", family), ("stratum", index % 4),
        )}

    exposure = {name: [record(130 + i, 2000 + i)] for i, name in enumerate(sorted(PARTITIONS))}
    exposure["rehearsal"].append(record(0, 3000))
    return [record(i // 8, i) for i in range(968)], exposure


def run_opaque(content, expected_sha, supplement_sha):
    if sha(content) != expected_sha:
        raise ValueError("Independent bundle digest differs")
    bundle = json.loads(content)
    if set(bundle) != {"attestation", "pool", "exposures"}:
        raise ValueError("Invalid opaque envelope")
    attestation = bundle["attestation"]
    if (set(attestation) != FIELDS or not all(fingerprint(v) for v in attestation.values())
        or attestation["supplement_sha256"] != supplement_sha
        or attestation["exposure_sha256"] != sha(serialize(bundle["exposures"]))):
        raise ValueError("Opaque bundle commitments differ")
    return {"mode": "opaque enrollment; custodian authentication and source attestation external",
            "bundle_sha256": expected_sha, **attestation, **enroll(bundle["pool"], bundle["exposures"])}


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true")
    source.add_argument("--opaque-bundle", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        pin = verify_pins()
        supplement_sha = pin["sha256"][SUPPLEMENT]
        if args.fixture:
            result = {"mode": "synthetic fixture only", **enroll(*fixture())}
        else:
            if not fingerprint(args.expected_sha256):
                raise ValueError("Expected opaque bundle SHA-256 is required")
            result = run_opaque(args.opaque_bundle.read_bytes(), args.expected_sha256, supplement_sha)
        result.update(v1_sha256=pin["frozen_v1_sha256"], supplement_sha256=supplement_sha,
                      algorithm_sha256=pin["sha256"]["scripts/phase6_family.py"],
                      confirmatory_inference_run=False)
        with args.output.open("xb") as output:
            output.write(serialize(result))
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        parser.exit(1, "Opaque handoff rejected. No approved enrollment output was produced.\n")
    print(f"{result['mode']}: {len(result['enrolled'])} records")


if __name__ == "__main__":
    main()
