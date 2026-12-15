import numpy as np

from scripts.analyze_phase4 import choose, feature_correlations
from scripts.train_phase3_monitors import INTERNAL


def test_ranked_replay_obeys_coverage_and_revision_budget():
    confidence = [0.1, 0.9, 0.5, 0.5]
    assert choose(confidence, 2, True).tolist() == [1, 2]
    assert choose(confidence, 2, False).tolist() == [0, 2]


def test_constant_features_are_reported_without_invalid_correlations():
    features = [dict(zip(INTERNAL, [0.2, 0.1, 0.9, 1.0])),
                dict(zip(INTERNAL, [0.5, 0.4, 0.6, 1.0]))]
    result = feature_correlations(features)
    assert result["constant"] == ["sample_agreement"]
    assert np.asarray(result["matrix"]).shape == (3, 3)
