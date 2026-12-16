import pytest

from scripts.phase7_opaque_handoff import fixture, run_opaque, serialize, sha


def test_opaque_wrapper_fits_960_and_pins_exposure():
    pool, exposures = fixture()
    supplement = sha(b"supplement")
    bundle = {"pool": pool, "exposures": exposures, "attestation": {
        "dataset_sha256": sha(b"dataset"),
        "runner_attestation_sha256": sha(b"runner"),
        "parent_attestation_sha256": sha(b"parent"),
        "exposure_sha256": sha(serialize(exposures)),
        "supplement_sha256": supplement,
    }}
    frozen = serialize(bundle)
    output = run_opaque(frozen, sha(frozen), supplement)
    assert len(output["enrolled"]) == 960
    assert len({row["family"] for row in output["enrolled"]}) == 120
    assert output["excluded_overlap_cases"] == 8
    with pytest.raises(ValueError, match="bundle digest"):
        run_opaque(frozen, sha(b"not the bundle"), supplement)
    exposures["training"].append(pool[-1])
    modified = serialize(bundle)
    with pytest.raises(ValueError, match="commitments"):
        run_opaque(modified, sha(modified), supplement)
