import pytest

from scripts.phase6_structure import Atom, canonical, register
from scripts.phase6_structure_development import exposed_proofwriter


def test_global_and_rule_local_renaming_with_all_input_orders_reversed():
    p, q, r = Atom("p", ("a",)), Atom("q", ("a",)), Atom("r", ("a",))
    x, y, z = Atom("p", ("?x",)), Atom("q", ("?x",)), Atom("r", ("?x",))
    before = canonical([p, q], [((x, y), z), ((z,), x)], r)
    i, j, k = Atom("dog", ("b",)), Atom("cat", ("b",)), Atom("bird", ("b",))
    v, w, u = Atom("dog", ("?u",)), Atom("cat", ("?u",)), Atom("bird", ("?u",))
    after = canonical([j, i], [((u,), v), ((w, v), u)], k)
    assert before == after


def test_negation_conjunction_and_query_role_are_structural():
    p, q, r = (Atom(name, ("a",)) for name in ("p", "q", "r"))
    base = canonical([p, q], [((p, q), r)], r)
    assert base != canonical([p, q], [((p,), r), ((q,), r)], r)
    assert base != canonical([p, q], [((p, Atom("q", ("a",), True)), r)], r)
    assert base != canonical([p, q], [((p, q), r)], p)
    assert base != canonical([p, q], [((p, q), r)], Atom("r", ("a",), True))


def test_binary_slots_and_repeated_argument_bindings_with_anchored_endpoint():
    anchor = Atom("marker", ("alice",))
    forward = Atom("likes", ("alice", "bob"))
    backward = Atom("likes", ("bob", "alice"))
    reflexive = Atom("likes", ("alice", "alice"))
    assert canonical([anchor], [], forward) != canonical([anchor], [], backward)
    assert canonical([anchor], [], forward) != canonical([anchor], [], reflexive)
    assert canonical([anchor], [], forward) == canonical(
        [Atom("k", ("x",))], [], Atom("rel", ("x", "y")),
    )


def test_chain_topology_and_variable_sharing_survive_renaming():
    p, q, r = (Atom(name, ("a",)) for name in ("p", "q", "r"))
    assert canonical([p], [((p,), q), ((q,), r)], r) != canonical([p], [((p,), q), ((p,), r)], r)
    pair = Atom("rel", ("?a", "?b"))
    head = Atom("p", ("?a",))
    left = canonical([p], [((pair, Atom("type", ("?b",))), head)], p)
    right = canonical([p], [((pair, Atom("type", ("?a",))), head)], p)
    assert left != right


def test_collision_guard_and_nonpublication_at_resource_limit():
    known = {}
    assert register(known, b"a", digest=lambda _: "same") == "same"
    with pytest.raises(ValueError, match="collision"):
        register(known, b"b", digest=lambda _: "same")
    p = Atom("p", ("a",))
    with pytest.raises(ValueError, match="state limit"):
        canonical([p, p], [], p, state_limit=1)


def test_fixture_loader_rejects_reserved_split_before_opening_files():
    with pytest.raises(ValueError, match="Only the exposed"):
        list(exposed_proofwriter("test"))
