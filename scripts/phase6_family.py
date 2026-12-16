"""Frozen structural supplement algorithms. This module has no dataset loader."""
from collections import defaultdict, deque
from hashlib import sha256
from re import fullmatch
from unicodedata import normalize

from scripts.phase6_structure import Atom, canonical

SEED = 20261223
TARGET = 960
CAP = 8
PARTITIONS = {"training", "calibration", "development", "rehearsal"}
FIELDS = {"sample", "theory", "instance", "lineage", "skeleton", "stratum"}


def key_text(text):
    if not isinstance(text, str) or not normalize("NFC", text).strip():
        raise ValueError("Invalid structural symbol")
    return normalize("NFC", text).strip()


def skeleton(parent_rules, parent_query, *, parent_verified):
    """Unsigned family key from a custody-verified parent dependency core."""
    if parent_verified is not True or parent_rules is None or parent_query is None:
        raise ValueError("Unverified parent template")

    def unsigned(atom):
        return Atom(key_text(atom.predicate), tuple(map(key_text, atom.arguments)))

    query = unsigned(parent_query)
    rules = set()
    for body, head in parent_rules:
        atoms = {unsigned(atom) for atom in body}
        rules.add((tuple(sorted(atoms, key=lambda a: (a.predicate, a.arguments))), unsigned(head)))
    reachable = {(query.predicate, len(query.arguments))}
    retained = set()
    while True:
        relevant = {rule for rule in rules if (rule[1].predicate, len(rule[1].arguments)) in reachable}
        if relevant == retained:
            return canonical((), retained, query)
        retained = relevant
        reachable.update((atom.predicate, len(atom.arguments)) for body, _ in retained for atom in body)


def rank(kind, value):
    return sha256(f"{SEED}:{kind}:{value}".encode()).hexdigest(), value


def fingerprint(value):
    return isinstance(value, str) and bool(fullmatch(r"[a-f0-9]{64}", value))


def enroll(pool, exposures):
    """Match opaque eligible records to bounded family slots, with theory capacity one."""
    if set(exposures) != PARTITIONS or any(not rows for rows in exposures.values()):
        raise ValueError("Every exposure partition is required")
    prior = [row for rows in exposures.values() for row in rows]
    all_rows = [*pool, *prior]
    if any(set(row) != FIELDS or any(not fingerprint(v) for v in row.values()) for row in all_rows):
        raise ValueError("Only approved opaque record fields are accepted")
    if len({row["sample"] for row in pool}) != len(pool):
        raise ValueError("Duplicate candidate sample identifier")

    parents = {}

    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in all_rows:
        keys = sorted({root((kind, row[kind])) for kind in ("lineage", "skeleton", "theory", "instance", "sample")})
        for key in keys[1:]:
            parents[key] = keys[0]
    exposed = {root(("sample", row["sample"])) for row in prior}
    families = defaultdict(dict)
    excluded = 0
    for row in sorted(pool, key=lambda item: rank("sample", item["sample"])):
        family = root(("sample", row["sample"]))
        if family in exposed:
            excluded += 1
            continue
        families[family].setdefault(row["theory"], row)
    if len(families) < TARGET // CAP:
        raise ValueError(f"Insufficient eligible family components: {len(families)}")

    ordered = sorted(families, key=lambda f: rank("family", f"{f[0]}:{f[1]}"))
    choices = {family: sorted(rows, key=lambda theory: rank("theory", rows[theory]["sample"]))
               for family, rows in families.items()}
    matched, assigned = {}, {}

    def augment(start):
        queue = deque([start])
        seen_slots, via = {start}, {}
        while queue:
            slot = queue.popleft()
            for theory in choices[slot[0]]:
                if theory in via:
                    continue
                via[theory] = slot
                owner = matched.get(theory)
                if owner is None:
                    while theory is not None:
                        slot = via[theory]
                        previous = assigned.get(slot)
                        matched[theory] = slot
                        assigned[slot] = theory
                        theory = previous
                    return True
                if owner not in seen_slots:
                    seen_slots.add(owner)
                    queue.append(owner)
        return False

    for round_number in range(CAP):
        for family in ordered:
            augment((family, round_number))
            if len(assigned) == TARGET:
                enrolled = []
                for slot, theory in sorted(assigned.items(), key=lambda item: (
                    item[0][1], rank("family", f"{item[0][0][0]}:{item[0][0][1]}")
                )):
                    row = families[slot[0]][theory]
                    family_id = sha256(f"{SEED}:component:{slot[0][0]}:{slot[0][1]}".encode()).hexdigest()
                    enrolled.append({"sample": row["sample"], "family": family_id, "stratum": row["stratum"]})
                return {"seed": SEED, "excluded_overlap_cases": excluded,
                        "eligible_family_components": len(families), "enrolled": enrolled}
    raise ValueError(f"Insufficient assignable cases: {len(assigned)}")
