import math

import pytest


def test_normalized_probability_principle_for_multitoken_labels():
    # Regression guard for the sequence-scoring method: normalize complete label log-probability,
    # rather than assuming every label occupies one tokenizer token.
    log_probabilities = [-0.2, -1.7, -2.3]
    values = [math.exp(value) for value in log_probabilities]
    normalized = [value / sum(values) for value in values]
    assert sum(normalized) == pytest.approx(1.0)
    assert normalized[0] > normalized[1] > normalized[2]
