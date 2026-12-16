"""Audit the existing ProofWriter locator pool in an aggregate-only worker."""
import json
from hashlib import file_digest, sha256
from pathlib import Path
from re import fullmatch

LOCATORS = Path("data/processed/proofwriter_manifests")
ARCHIVE = Path("data/raw/proofwriter/proofwriter-dataset-V2020.12.3.zip")
RELEASE = ARCHIVE.with_suffix("")
ORIGINAL_AUDIT = Path("results/data_audit/proofwriter_v2020_12_3.json")
PROTOCOL = Path("docs/research_protocol/phase6_confirmatory_protocol.md")
OUTPUT = Path("results/phase6/source_metadata_audit.json")
DEPTHS = ("depth-0", "depth-1", "depth-2", "depth-3", "depth-5")
FIELDS = {"example_id", "theory_hash", "source_file", "source_line", "question_id", "depth_partition"}
ARCHIVE_SHA = "bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26"


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                raise ValueError("Malformed audit input") from None


def locator_summary(split):
    path = LOCATORS / f"{split}.jsonl"
    allowed_stem = {"train": "meta-train", "calibration": "meta-train",
                    "development": "meta-dev", "test": "meta-test"}[split]
    samples, theories = set(), set()
    rows = 0
    for row in records(path):
        if set(row) != FIELDS:
            raise ValueError("A locator contains fields outside the metadata schema")
        source = Path(row["source_file"])
        depth = row["depth_partition"]
        ordinal = row["source_line"]
        if (depth not in DEPTHS or source.parts[-3:] != ("OWA", depth, f"{allowed_stem}.jsonl")
            or type(ordinal) is not int or ordinal <= 0 or not fullmatch("[0-9a-f]{64}", row["theory_hash"])):
            raise ValueError("A locator violates the pinned split schema")
        expected = f"{depth}:{allowed_stem}:{ordinal}:{row['question_id']}"
        if row["example_id"] != expected:
            raise ValueError("Inconsistent locator identity")
        samples.add(expected)
        theories.add(row["theory_hash"])
        rows += 1
    return samples, theories, {"rows": rows, "unique_sample_ids": len(samples), "unique_theory_hashes": len(theories),
                               "locator_sha256": digest(path)}


def exposure_summary(sealed_theories):
    files = {
        "phase2_contingency": "results/phase2_ollama_pilot/inference.jsonl",
        "phase3_original": "results/phase3_candidates/inference.jsonl",
        "phase3_corrected": "results/runs/phase3_exclusion_corrected/inference.jsonl",
        "phase4": "results/runs/phase4_cohort/inference.jsonl",
        "phase4_trajectory_train_and_dev": "results/runs/phase4_regulation/outcomes.jsonl",
        "phase5": "data/processed/phase5/inputs_inference.jsonl",
        "phase5_trajectory_replay": "results/runs/phase5_trajectories_v2/outcomes.jsonl",
        "phase6_trajectory_train_and_dev": "results/runs/phase6/trajectories/initial_packets.jsonl",
        "phase6_live_rehearsal": "results/runs/phase6_closeout/inputs.jsonl",
    }
    for phase in ("phase3_qlora", "phase4_qlora", "phase5"):
        for path in sorted((Path("data/processed") / phase).glob("FT*.jsonl")):
            files[f"{phase}/{path.name}"] = path
    checked = {}
    for name, location in files.items():
        path = Path(location)
        source_digest = digest(path)
        total, counts, overlap = 0, 0, 0
        for row in records(path):
            total += 1
            if row.get("split") == "test":
                raise ValueError("An exposure input unexpectedly references test")
            evidence = row.get("evidence")
            prompt = row.get("prompt", row.get("direct_cost", {}).get("prompt", ""))
            if evidence is None and "Evidence: " in prompt:
                evidence = prompt.split("Evidence: ", 1)[1].split("\nClaim:", 1)[0].split("\nQuestion:", 1)[0]
            if not isinstance(evidence, str) or not evidence.strip():
                continue
            counts += 1
            overlap += sha256(evidence.strip().lower().encode()).hexdigest() in sealed_theories
        checked[name] = {"total_rows": total, "checkable_visible_theory_rows": counts,
                         "uncheckable_rows": total - counts, "exact_theory_overlap_rows": overlap,
                         "source_file_sha256": source_digest}
        if name == "phase5_trajectory_replay":
            projection = Path("data/processed/phase6_audit/ravel_exposure.json")
            if projection.is_file():
                reconstructed = json.loads(projection.read_text(encoding="utf-8"))
                hashes = reconstructed["hashes"]
                if (reconstructed["replay_sha256"] != source_digest or len(hashes) != total
                    or any(not fullmatch("[0-9a-f]{64}", value) for value in hashes)):
                    raise ValueError("Generated replay projection is not bound to its archived run")
                checked[name].update(checkable_visible_theory_rows=total, uncheckable_rows=0,
                                     exact_theory_overlap_rows=sum(value in sealed_theories for value in hashes),
                                     reconstructed_projection_sha256=digest(projection))
    return checked


def main():
    archive_hash = digest(ARCHIVE)
    if archive_hash != ARCHIVE_SHA:
        raise ValueError("The ProofWriter archive differs from the recorded release")
    historical = json.loads(ORIGINAL_AUDIT.read_text(encoding="utf-8"))
    by_depth = {Path(row["path"]).parent.name: row for row in historical["files"]
                if Path(row["path"]).name == "meta-test.jsonl"}
    release_files = {}
    for depth in DEPTHS:
        pin = by_depth[depth]
        path = RELEASE / "OWA" / depth / "meta-test.jsonl"
        actual = digest(path)
        if actual != pin["sha256"]:
            raise ValueError("Extracted release file differs from its historical digest")
        release_files[depth] = {"source_file_sha256": actual, "bytes": path.stat().st_size}
    held_samples, held_theories, held = locator_summary("test")
    if held["rows"] != sum(by_depth[depth]["questions"] for depth in DEPTHS):
        raise ValueError("Held-out locator count differs from source audit")
    comparisons = {}
    for split in ("train", "calibration", "development"):
        ids, theories, audit = locator_summary(split)
        comparisons[split] = {**audit, "shared_locator_ids": len(held_samples & ids),
                              "shared_exact_theory_hashes": len(held_theories & theories)}
    protocol_hash = sha256(PROTOCOL.read_text(encoding="utf-8").encode()).hexdigest()
    if protocol_hash != json.loads(PROTOCOL.with_suffix(".sha256.json").read_text(encoding="utf-8"))["sha256"]:
        raise ValueError("Frozen protocol differs")
    result = {
        "stage": "authorized metadata audit of the existing source pool",
        "protocol_sha256": protocol_hash,
        "custody": "local isolated-mode process; no third-party attestation",
        "held_out_question_label_or_proof_fields_decoded": False, "confirmatory_inference_run": False,
        "source_release": "ProofWriter V2020.12.3, OWA depths 0, 1, 2, 3, 5",
        "release_archive_sha256": archive_hash, "held_out_source_files": release_files,
        "held_out_locator_pool": held, "exact_proofwriter_partition_checks": comparisons,
        "exact_project_exposure_checks": exposure_summary(held_theories),
        "registered_confirmatory_inventory": None,
        "structural_template_overlap": None,
        "structural_family_count": None,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("Verified pinned release bytes and audited locator metadata. Exported aggregates only.")


if __name__ == "__main__":
    main()
