from verification import ForwardChainer, Literal, Rule, TruthStatus


def test_multistep_and_open_world():
    a, b, c = (Literal(name, "x") for name in ("a", "b", "c"))
    engine = ForwardChainer([a], [Rule((a,), b, "r1"), Rule((b,), c, "r2")])
    result = engine.verify(c)
    assert result.status is TruthStatus.TRUE
    assert result.proof[-2:] == ("r1", "r2")
    assert engine.verify(Literal("missing", "x")).status is TruthStatus.UNKNOWN


def test_explicit_false_and_conflict_do_not_explode():
    p = Literal("p", "x")
    engine = ForwardChainer([p, p.complement()], [])
    assert engine.verify(p).status is TruthStatus.CONFLICT
    assert engine.verify(Literal("unrelated", "x")).status is TruthStatus.UNKNOWN
    assert ForwardChainer([p.complement()], []).verify(p).status is TruthStatus.FALSE

