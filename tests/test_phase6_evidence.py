from scripts.phase6_leakage_audit import verify_visible
from scripts.phase6_trajectories import make_cases


def test_rendered_verification_uses_evidence_and_a_negated_rule_head():
    rule = "If entity is calm. and entity is young. then entity is not swift."
    query = "entity is swift."
    assert verify_visible(f"entity is calm. entity is young. {rule}", query) == "false"
    assert verify_visible(f"entity is calm. {rule}", query) == "unknown"


def test_phase6_cases_hold_out_families_and_keep_misleading_documents_out_of_truth():
    cases = make_cases()
    train = {row["family"] for row in cases if row["split"] == "train"}
    development = {row["family"] for row in cases if row["split"] == "development"}
    assert train.isdisjoint(development)
    assert len(cases) == len({row["example_id"] for row in cases}) == 240
    misleading = [row for row in cases if row["mode"] == 6]
    assert len(misleading) == 30
    assert all(row["document"] == row["question"] and row["gold"] == "False" for row in misleading)
    assert all(row["visible_verifier"] == "Unknown" for row in misleading)
