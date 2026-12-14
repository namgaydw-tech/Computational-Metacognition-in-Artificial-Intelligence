import numpy as np

from calibration import LogisticCalibrator, TemperatureScaler


def test_temperature_scaling_returns_probabilities_and_positive_temperature():
    logits = np.array([[4.0, 1.0], [3.0, 0.0], [0.0, 3.0], [1.0, 4.0]])
    labels = np.array([0, 1, 1, 0])
    scaler = TemperatureScaler().fit(logits, labels)
    probabilities = scaler.transform(logits)
    assert scaler.temperature > 0
    assert np.allclose(probabilities.sum(axis=1), 1)


def test_logistic_calibration_requires_both_classes():
    calibrated = LogisticCalibrator(2).fit([0.1, 0.3, 0.8, 0.9], [0, 0, 1, 1]).transform([0.2, 0.85])
    assert calibrated[0] < calibrated[1]
