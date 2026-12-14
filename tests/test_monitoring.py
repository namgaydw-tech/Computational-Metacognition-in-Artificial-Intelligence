import math

import pytest

from monitoring import agreement, entropy, features_from_probabilities


def test_entropy_and_agreement():
    assert entropy([1.0, 0.0, 0.0]) == 0.0
    assert entropy([1 / 3] * 3) == pytest.approx(math.log(3))
    assert agreement(["T", "T", "F"]) == pytest.approx(2 / 3)


def test_feature_validation_and_verifier_ablation():
    feature = features_from_probabilities([0.7, 0.2, 0.1], ["T"], verifier_supports=True)
    assert len(feature.vector(True)) == 8
    assert len(feature.vector(False)) == 6
    with pytest.raises(ValueError):
        features_from_probabilities([0.8, 0.8], ["T"])

