from scripts.train_phase3_controller import ControlledState, action_losses, oracle_action


def test_oracle_never_selects_exhausted_action():
    state = ControlledState(0.2, 0, 0, 0, 0, 0, 0)
    assert action_losses(state)["RETRIEVE"] == float("inf")
    assert action_losses(state)["REVISE"] == float("inf")
    assert oracle_action(state) in {"ANSWER", "ABSTAIN"}


def test_oracle_prefers_answer_when_reliable_and_supported():
    state = ControlledState(0.97, 1, 1, 0, 1, 1, 0)
    assert oracle_action(state) == "ANSWER"
