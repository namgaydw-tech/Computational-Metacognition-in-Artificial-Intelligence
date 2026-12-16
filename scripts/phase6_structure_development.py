"""Rehearse the candidate canonicalizer using only explicitly exposed sources."""
import json
import re
from collections import Counter
from itertools import combinations, islice
from pathlib import Path

from data.proofwriter_logic import ATOM, VARIABLES
from scripts.phase5_exact import read
from scripts.phase6_closeout import protocol_hash
from scripts.phase6_structure import Atom, canonical, register
from scripts.phase6_trajectories import make_cases
from scripts.train_qlora import file_hash

RELEASE = Path("data/raw/proofwriter/proofwriter-dataset-V2020.12.3/OWA")


def ground(parts):
    predicate, entity, negative = parts
    return Atom(predicate, (entity,), negative)


def build(logic):
    return (tuple(map(ground, logic["facts"])),
            [(tuple(map(ground, body)), ground(head)) for body, head in logic["rules"]],
            ground(logic["query"]))


def proof_atom(parts):
    subject, relation, object_, sign = parts

    def term(value):
        return "?" + value.lower() if value.lower() in VARIABLES else value

    if relation == "is":
        return Atom(object_, (term(subject),), sign != "+")
    return Atom(relation, (term(subject), term(object_)), sign != "+")


def exposed_proofwriter(official):
    if official not in {"train", "dev"}:
        raise ValueError("Only the exposed train and development sources are supported")
    for depth in (0, 1, 2, 3, 5):
        with (RELEASE / f"depth-{depth}" / f"meta-{official}.jsonl").open(encoding="utf-8") as stream:
            for line in islice(stream, 4):
                row = json.loads(line)
                facts = [proof_atom(ATOM.fullmatch(r["representation"].strip()).groups())
                         for r in row["triples"].values()]
                rules = []
                for r in row["rules"].values():
                    pattern = r["representation"]
                    if not re.fullmatch(r"\(\(X(?: X)*\) -> X\)", ATOM.sub("X", pattern)):
                        raise ValueError("Unsupported exposed rule syntax")
                    *body, head = map(proof_atom, ATOM.findall(pattern))
                    rules.append((body, head))
                for question in islice(row["questions"].values(), 2):
                    yield facts, rules, proof_atom(ATOM.fullmatch(question["representation"].strip()).groups())


def main():
    implementation = Path("scripts/phase6_structure.py")
    trajectories = make_cases(include_visible_logic=True)
    rehearsal = read(Path("results/runs/phase6_closeout/inputs.jsonl"))
    if any(row["split"] != "development" for row in rehearsal):
        raise ValueError("Unexpected rehearsal split")
    sources = {
        "constructed_training": (build(row["visible_logic"]) for row in trajectories if row["split"] == "train"),
        "constructed_development": (build(row["visible_logic"])
                                    for row in trajectories if row["split"] == "development"),
        "live_development_rehearsal": (build(row["visible_logic"]) for row in rehearsal),
        "proofwriter_exposed_train_fixture": exposed_proofwriter("train"),
        "proofwriter_exposed_dev_fixture": exposed_proofwriter("dev"),
        "independently_authored_unit_rehearsal": (
            ([Atom("anchor", ("left",)), Atom("edge", ("left", "right"))],
             [((Atom("edge", ("?u", "?v")), Atom("anchor", ("?u",), negative)), Atom("target", ("?v",)))],
             Atom("target", (endpoint,), query_negative))
            for negative in (False, True) for query_negative in (False, True) for endpoint in ("left", "right")
        ),
    }
    known = {}
    result = {}
    fingerprints = {}
    for source, cases in sources.items():
        distinct = Counter()
        total = skipped = 0
        for facts, rules, query in cases:
            total += 1
            try:
                encoded = canonical(facts, rules, query)
                permuted = canonical(list(reversed(facts)), [(list(reversed(body)), head)
                                                             for body, head in reversed(rules)], query)
            except ValueError as error:
                if str(error) != "Exact canonicalization exceeded its state limit":
                    raise
                skipped += 1
                continue
            if encoded != permuted:
                raise ValueError("Canonical representation changed under reordering")
            distinct[register(known, encoded)] += 1
        result[source] = {"cases": total, "canonicalized": total - skipped, "state_limit_failures": skipped,
                          "distinct_exact_graphs": len(distinct)}
        fingerprints[source] = set(distinct)
    artifact = {
        "run_id": "phase6-development-structural-prototype", "test_opened": False,
        "protocol_v1_sha256": protocol_hash(), "implementation_sha256": file_hash(implementation),
        "fixture_runner_sha256": file_hash(Path(__file__)),
        "scope": "unapproved exact graph prototype; no enrollment family counts",
        "sources": result,
        "exact_graph_overlap_in_exposed_fixtures": {
            f"{a}__{b}": len(fingerprints[a] & fingerprints[b]) for a, b in combinations(fingerprints, 2)
        },
    }
    path = Path("results/phase6/structural_prototype.json")
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
