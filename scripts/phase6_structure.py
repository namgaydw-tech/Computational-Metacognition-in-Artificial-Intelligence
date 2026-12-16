"""Development prototype for exact colored-graph canonicalization."""
import json
from dataclasses import dataclass
from hashlib import sha256


@dataclass(frozen=True)
class Atom:
    predicate: str
    arguments: tuple[str, ...]
    negative: bool = False


def canonical(facts, rules, query, *, state_limit=10_000):
    """Encode literal occurrence roles, bindings and ordered argument positions."""
    colors, edges, symbols = [], [], {}

    def node(color):
        index = len(colors)
        colors.append(color)
        edges.append(set())
        return index

    def link(a, b):
        edges[a].add(b)
        edges[b].add(a)

    def symbol(key, color):
        if key not in symbols:
            symbols[key] = node(color)
        return symbols[key]

    def occurrence(atom, role, owner=None):
        arity = len(atom.arguments)
        if arity not in (1, 2) or type(atom.negative) is not bool:
            raise ValueError("Unsupported atom")
        literal = node(f"{role}:{arity}:{int(atom.negative)}")
        link(literal, symbol(("predicate", arity, atom.predicate), f"predicate:{arity}"))
        if owner is not None:
            link(literal, owner)
        for position, arg in enumerate(atom.arguments):
            variable = arg.startswith("?")
            if variable and owner is None:
                raise ValueError("Free variable in a fact or query")
            value = symbol(("variable", owner, arg) if variable else ("entity", arg),
                           "variable" if variable else "entity")
            slot = node(f"argument:{position}")
            link(literal, slot)
            link(slot, value)

    for atom in facts:
        occurrence(atom, "fact")
    for body, head in rules:
        if not body:
            raise ValueError("Rule antecedent is empty")
        owner = node("rule")
        for atom in body:
            occurrence(atom, "body", owner)
        occurrence(head, "head", owner)
    occurrence(query, "query")
    by_color = {}
    for index, color in enumerate(colors):
        by_color.setdefault(color, []).append(index)
    partition = tuple(tuple(by_color[c]) for c in sorted(by_color))
    explored = 0

    def search(cells):
        nonlocal explored
        explored += 1
        if explored > state_limit:
            raise ValueError("Exact canonicalization exceeded its state limit")
        while True:
            cell_id = {idx: cell for cell, group in enumerate(cells) for idx in group}
            refined = []
            for group in cells:
                buckets = {}
                for idx in group:
                    key = tuple(sorted(cell_id[n] for n in edges[idx]))
                    buckets.setdefault(key, []).append(idx)
                refined.extend(tuple(buckets[key]) for key in sorted(buckets))
            if len(refined) == len(cells):
                break
            cells = tuple(refined)
        unresolved = next((i for i, group in enumerate(cells) if len(group) > 1), None)
        if unresolved is None:
            ordered = [group[0] for group in cells]
            return tuple((colors[idx], tuple(sorted(cell_id[n] for n in edges[idx]))) for idx in ordered)
        group = cells[unresolved]
        return min(search((*cells[:unresolved], (idx,), tuple(n for n in group if n != idx),
                           *cells[unresolved + 1:])) for idx in group)

    return json.dumps(search(partition), separators=(",", ":")).encode()


def register(known, encoding, *, digest=lambda value: sha256(value).hexdigest()):
    key = digest(encoding)
    if known.setdefault(key, encoding) != encoding:
        raise ValueError("Structural digest collision")
    return key
