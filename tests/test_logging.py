import json

from evaluation.logging import InferenceRecord, append_inference


def test_inference_log_excludes_evaluation_fields(tmp_path):
    path = tmp_path / "inference.jsonl"
    append_inference(path, InferenceRecord(
        run_id="r1", example_id="e1", model_revision="m1", candidate="True",
        probabilities={"True": 0.8, "False": 0.1, "Unknown": 0.1}, entropy=0.64,
        token_count=10, latency_seconds=0.2, peak_memory_bytes=0,
    ))
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["candidate"] == "True"
    assert "gold" not in payload
    assert "proof" not in payload
