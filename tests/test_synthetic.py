from collections import defaultdict

from data.synthetic import SyntheticGenerator


def test_theories_never_cross_splits_and_labels_are_verified():
    examples = SyntheticGenerator(7).generate(80)
    theory_splits = defaultdict(set)
    labels = set()
    for example in examples:
        theory_splits[example.theory_id].add(example.split)
        labels.add(example.label)
    assert all(len(splits) == 1 for splits in theory_splits.values())
    assert labels == {"true", "false", "unknown", "conflict"}


def test_generator_is_reproducible():
    left = SyntheticGenerator(9).generate(4)
    right = SyntheticGenerator(9).generate(4)
    assert left == right

