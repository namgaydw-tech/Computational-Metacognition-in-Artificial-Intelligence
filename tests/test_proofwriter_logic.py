import json
from pathlib import Path

import pytest

from data.proofwriter_logic import verify_question

REAL_FILE = Path("data/raw/proofwriter/proofwriter-dataset-V2020.12.3/OWA/depth-0/meta-dev.jsonl")


@pytest.mark.skipif(not REAL_FILE.exists(), reason="official ProofWriter release not acquired")
def test_independent_verifier_matches_real_proofwriter_record():
    item = json.loads(REAL_FILE.read_text(encoding="utf-8").splitlines()[0])
    expected = {True: "true", False: "false", "Unknown": "unknown"}
    for question in item["questions"].values():
        assert verify_question(item, question).status.value == expected[question["answer"]]
