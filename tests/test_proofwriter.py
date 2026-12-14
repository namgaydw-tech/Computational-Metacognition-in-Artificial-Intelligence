import json

from data.proofwriter import iter_records


def test_ingests_question_dictionary(tmp_path):
    path = tmp_path / "sample.jsonl"
    item = {
        "theory": "The cat is red.",
        "questions": {"Q1": {"id": "Q1", "question": "The cat is red.", "answer": True, "QDep": 0}},
    }
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")
    records = list(iter_records(path))
    assert len(records) == 1
    assert records[0].label == "true"
    assert len(records[0].source_sha256) == 64

