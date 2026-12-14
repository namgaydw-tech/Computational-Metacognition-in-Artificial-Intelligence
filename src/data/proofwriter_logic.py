"""Translate ProofWriter's unary Datalog representation into the independent verifier."""

from __future__ import annotations

import re
from itertools import product

from verification import ForwardChainer, Literal, Rule, VerificationResult

ATOM = re.compile(r'\("([^"]+)"\s+"([^"]+)"\s+"([^"]+)"\s+"([+~-])"\)')
VARIABLES = {"someone", "something", "they"}


def _instantiate(parts: tuple[str, str, str, str], bindings: dict[str, str]) -> Literal:
    subject, relation, object_, sign = parts
    subject = bindings.get(subject.lower(), subject)
    object_ = bindings.get(object_.lower(), object_)
    predicate = object_.lower() if relation == "is" else f"{relation.lower()}::{object_}"
    return Literal(predicate, subject, sign in {"-", "~"})


def parse_atom(representation: str, bindings: dict[str, str] | None = None) -> Literal:
    match = ATOM.fullmatch(representation.strip())
    if not match:
        raise ValueError(f"unsupported ProofWriter atom: {representation}")
    parts = match.groups()
    variables = {value.lower() for value in parts[:3] if value.lower() in VARIABLES}
    if variables and (bindings is None or not variables.issubset(bindings)):
        raise ValueError("variable atom requires complete entity bindings")
    return _instantiate(parts, bindings or {})


def translate(item: dict) -> tuple[tuple[Literal, ...], tuple[Rule, ...]]:
    fact_matches = [ATOM.fullmatch(triple["representation"].strip()) for triple in item["triples"].values()]
    if not all(fact_matches):
        raise ValueError("unsupported fact representation")
    fact_parts = [match.groups() for match in fact_matches if match]
    facts = tuple(_instantiate(parts, {}) for parts in fact_parts)
    entities = set()
    for subject, relation, object_, _ in fact_parts:
        entities.add(subject)
        if relation != "is" and object_.lower() not in VARIABLES:
            entities.add(object_)
    entities = sorted(entities)
    rules = []
    for rule_id, source_rule in item["rules"].items():
        atom_parts = ATOM.findall(source_rule["representation"])
        if len(atom_parts) < 2:
            raise ValueError(f"unsupported ProofWriter rule: {source_rule['representation']}")
        variable_names = sorted({
            value.lower() for parts in atom_parts for value in parts[:3]
            if value.lower() in VARIABLES
        })
        assignments = product(entities, repeat=len(variable_names)) if variable_names else [()]
        for values in assignments:
            bindings = dict(zip(variable_names, values))
            literals = [_instantiate(parts, bindings) for parts in atom_parts]
            suffix = ",".join(f"{name}={value}" for name, value in bindings.items()) or "ground"
            rules.append(Rule(tuple(literals[:-1]), literals[-1], f"{rule_id}:{suffix}"))
    return facts, tuple(rules)


def verify_question(item: dict, question: dict) -> VerificationResult:
    facts, rules = translate(item)
    query = parse_atom(question["representation"])
    return ForwardChainer(facts, rules).verify(query)
