import pytest

from evaluation import classification_metrics, expected_calibration_error, risk_coverage_curve


def test_metrics_and_risk_coverage():
    metrics = classification_metrics(["T", "F", "U"], ["T", "F", "F"])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert expected_calibration_error([1, 0], [0.9, 0.2], 2) == pytest.approx(0.15)
    curve = risk_coverage_curve([1, 0, 1], [0.9, 0.2, 0.8])
    assert curve[0]["risk"] == 0
    assert curve[-1]["coverage"] == 1
