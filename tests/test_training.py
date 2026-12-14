from training import CorrectnessEstimator


def test_logistic_correctness_estimator_trains_on_cpu():
    x = [[0.1, 0.9], [0.2, 0.8], [0.8, 0.2], [0.9, 0.1]] * 4
    y = [0, 0, 1, 1] * 4
    model = CorrectnessEstimator(3).fit(x, y)
    scores = model.predict_proba([[0.15, 0.85], [0.85, 0.15]])
    assert scores[0] < scores[1]
    assert model.evaluate(x, y)["brier"] < 0.25

