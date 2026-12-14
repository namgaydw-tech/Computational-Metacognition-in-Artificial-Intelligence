from controller import Action, PolicyConfig, PolicyState, ThresholdPolicy


def state(**changes):
    values = {
        "estimated_correctness": 0.8, "evidence_available": True,
        "evidence_compatible": True, "verifier_supports": True, "verifier_conflicts": False,
    }
    values.update(changes)
    return PolicyState(**values)


def test_policy_actions_and_retry_limits():
    policy = ThresholdPolicy(PolicyConfig(max_retrievals=1, max_revisions=1))
    assert policy.decide(state()) is Action.ANSWER
    assert policy.decide(state(evidence_available=False)) is Action.RETRIEVE
    assert policy.decide(state(evidence_available=False, retrievals_used=1)) is Action.ANSWER
    assert policy.decide(state(verifier_conflicts=True)) is Action.REVISE
    assert policy.decide(state(verifier_conflicts=True, revisions_used=1)) is Action.ABSTAIN


def test_unknown_answer_is_not_operational_abstention():
    # Semantic labels never enter the controller; ANSWER can carry an UNKNOWN candidate.
    policy = ThresholdPolicy()
    assert policy.decide(state()) is Action.ANSWER
