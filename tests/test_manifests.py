from scripts.prepare_proofwriter_manifests import train_partition


def test_manifest_partition_is_deterministic_and_theory_keyed():
    keys = [f"theory-{index}" for index in range(200)]
    first = [train_partition(key, 11) for key in keys]
    second = [train_partition(key, 11) for key in keys]
    assert first == second
    assert {"train", "calibration"}.issubset(set(first))
