from scripts.run_phase3_regulation import Branch, rollout
from scripts.train_phase3_controller import threshold_action


def test_fixed_policy_retrieves_once_and_can_answer_unknown():
    branch = Branch("unrelated fact", "Unknown", "Unknown", 0.95)
    result, steps = rollout(
        branch, lambda: (None, {"document": None}), None, threshold_action, float,
    )
    assert result == "Unknown"
    assert [step["action"] for step in steps] == ["RETRIEVE", "ANSWER"]


def test_monitor_intervention_changes_control_with_fixed_candidate():
    branch = Branch("proof", "True", "True", 0.95)
    high, high_steps = rollout(branch, None, None, threshold_action, lambda _: 0.95)
    low, low_steps = rollout(branch, None, lambda current: (current, {}), threshold_action, lambda _: 0.1)
    assert (high, low) == ("True", "Abstain")
    assert [step["action"] for step in high_steps] == ["ANSWER"]
    assert [step["action"] for step in low_steps] == ["REVISE", "ABSTAIN"]
