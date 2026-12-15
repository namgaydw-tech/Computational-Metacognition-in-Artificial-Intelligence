import pytest

from scripts.train_phase3_monitors import load_rows


def test_monitor_training_rejects_theory_leakage(tmp_path):
    path = tmp_path / "features.jsonl"
    rows = [
        '{"theory_id":"same","split":"train","correct":1}',
        '{"theory_id":"same","split":"calibration","correct":0}',
        '{"theory_id":"dev-a","split":"development","correct":1}',
        '{"theory_id":"dev-b","split":"development","correct":0}',
    ]
    path.write_text("\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="theory leakage"):
        load_rows(path)
