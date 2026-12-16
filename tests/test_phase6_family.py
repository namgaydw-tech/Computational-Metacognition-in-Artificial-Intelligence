from hashlib import sha256

import pytest

from scripts.phase6_family import PARTITIONS, enroll, skeleton
from scripts.phase6_structure import Atom, canonical


def test_polarity_and_distractors_do_not_split_family():
    p, q, other = (Atom(s, ("a",)) for s in ("p", "q", "irrelevant"))
    baseline = skeleton([((p,), q)], q, parent_verified=True)
    variant = [((Atom("p", ("a",), True),), Atom("q", ("a",), True)),
               ((other,), Atom("unrelated", ("a",)))]
    assert skeleton(variant, Atom("q", ("a",), True), parent_verified=True) == baseline


def test_evidence_access_changes_exact_state_but_keeps_certified_parent():
    p, q = Atom("p", ("a",)), Atom("q", ("a",))
    rules = [((p,), q)]
    full, masked = canonical([p], rules, q), canonical([], rules, q)
    assert full != masked
    assert len({skeleton(rules, q, parent_verified=True) for _ in (full, masked)}) == 1
    with pytest.raises(ValueError, match="Unverified parent"):
        skeleton([], q, parent_verified=False)
    with pytest.raises(ValueError, match="Unverified parent"):
        skeleton(None, q, parent_verified=True)


def test_family_retains_binding_conjunction_ordered_arguments_and_arity():
    p, q = Atom("p", ("?x",)), Atom("q", ("?x",))
    relation = Atom("rel", ("?x", "?y"))
    query = Atom("q", ("a",))
    first = [((p, relation), q)]
    enc = skeleton(first, query, parent_verified=True)
    assert enc == skeleton([((relation, p), q)], query, parent_verified=True)
    for other in ([((p,), q)], [((p, Atom("rel", ("?y", "?x"))), q)],
                  [((p, Atom("rel", ("?x",))), q)], [((p, Atom("rel", ("?x", "?x"))), q)]):
        assert enc != skeleton(other, query, parent_verified=True)
    renamed = [((Atom("s", ("?a",)), Atom("t", ("?a", "?b"))), Atom("u", ("?a",)))]
    assert enc == skeleton(renamed, Atom("u", ("z",)), parent_verified=True)


def opaque(value):
    return sha256(value.encode()).hexdigest()


def row(family, index):
    return {"sample": opaque(f"sample-{index}"), "theory": opaque(f"theory-{index}"),
            "instance": opaque(f"instance-{index}"), "lineage": opaque(f"lineage-{family}"),
            "skeleton": opaque(f"skeleton-{family}"), "stratum": opaque(f"stratum-{index % 3}")}


def test_opaque_enrollment_excludes_transitive_components_and_is_deterministic():
    pool = [row(i // 8, i) for i in range(968)]
    overlap = dict(row(130, 990), lineage=pool[0]["lineage"])
    exposure = {p: [row(130, 1000 + i)] for i, p in enumerate(sorted(PARTITIONS))}
    exposure["rehearsal"].append(dict(row(131, 999), skeleton=overlap["skeleton"]))
    # The exposed skeleton and the shared candidate lineage connect through a separate exposure row.
    exposure["training"].append(overlap)
    result = enroll(pool, exposure)
    assert result == enroll(list(reversed(pool)), exposure)
    assert len(result["enrolled"]) == 960
    assert len({r["family"] for r in result["enrolled"]}) == 120
    assert result["excluded_overlap_cases"] == 8
    with pytest.raises(ValueError, match="Insufficient"):
        enroll(pool[:-1], exposure)
    with pytest.raises(ValueError, match="opaque"):
        enroll([dict(pool[0], gold="True"), *pool[1:]], exposure)
