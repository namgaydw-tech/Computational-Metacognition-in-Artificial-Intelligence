"""Finite, open-world, paraconsistent forward chaining."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True, order=True)
class Literal:
    predicate: str
    entity: str
    negated: bool = False

    def complement(self) -> Literal:
        return Literal(self.predicate, self.entity, not self.negated)

    def __str__(self) -> str:
        return f"{'not ' if self.negated else ''}{self.predicate}({self.entity})"


@dataclass(frozen=True)
class Rule:
    antecedents: tuple[Literal, ...]
    consequent: Literal
    rule_id: str = ""


class TruthStatus(str, Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class VerificationResult:
    status: TruthStatus
    closure: frozenset[Literal]
    proof: tuple[str, ...]
    complement_proof: tuple[str, ...]


class ForwardChainer:
    def __init__(self, facts: Iterable[Literal], rules: Iterable[Rule]):
        self.facts = frozenset(facts)
        self.rules = tuple(rules)

    def closure(self) -> tuple[frozenset[Literal], dict[Literal, tuple[str, ...]]]:
        known = set(self.facts)
        proofs: dict[Literal, tuple[str, ...]] = {fact: ("FACT",) for fact in known}
        changed = True
        while changed:
            changed = False
            for index, rule in enumerate(self.rules):
                if rule.consequent in known or not set(rule.antecedents).issubset(known):
                    continue
                known.add(rule.consequent)
                rid = rule.rule_id or f"R{index}"
                premises = tuple(step for a in rule.antecedents for step in proofs[a])
                proofs[rule.consequent] = premises + (rid,)
                changed = True
        return frozenset(known), proofs

    def verify(self, query: Literal) -> VerificationResult:
        closure, proofs = self.closure()
        positive = query in closure
        negative = query.complement() in closure
        if positive and negative:
            status = TruthStatus.CONFLICT
        elif positive:
            status = TruthStatus.TRUE
        elif negative:
            status = TruthStatus.FALSE
        else:
            status = TruthStatus.UNKNOWN
        return VerificationResult(
            status=status,
            closure=closure,
            proof=proofs.get(query, ()),
            complement_proof=proofs.get(query.complement(), ()),
        )

