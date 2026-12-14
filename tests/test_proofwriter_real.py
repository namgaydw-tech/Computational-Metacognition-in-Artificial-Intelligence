from pathlib import Path

import pytest

from data.proofwriter import iter_records

REAL_FILE = Path("data/raw/proofwriter/proofwriter-dataset-V2020.12.3/OWA/depth-0/meta-dev.jsonl")


@pytest.mark.skipif(not REAL_FILE.exists(), reason="official ProofWriter release not acquired")
def test_real_proofwriter_schema_ingestion():
    records = list(iter_records(REAL_FILE))
    assert records
    assert {record.label for record in records} == {"true", "false", "unknown"}
    assert all(record.theory and record.question for record in records)
    assert all(len(record.source_sha256) == 64 for record in records)
