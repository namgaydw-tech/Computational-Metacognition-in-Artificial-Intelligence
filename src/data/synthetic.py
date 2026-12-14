"""Reproducible theory-level synthetic reasoning data."""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass

from verification import ForwardChainer, Literal, Rule

SPLITS = (("train", 0.60), ("calibration", 0.15), ("development", 0.15), ("test", 0.10))


def assign_split(theory_id: str, seed: int = 20261208) -> str:
    digest = hashlib.sha256(f"{seed}:{theory_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    total = 0.0
    for name, fraction in SPLITS:
        total += fraction
        if value < total:
            return name
    return "test"


@dataclass(frozen=True)
class SyntheticExample:
    example_id: str
    theory_id: str
    split: str
    facts: tuple[Literal, ...]
    rules: tuple[Rule, ...]
    query: Literal
    label: str
    proof: tuple[str, ...]
    complement_proof: tuple[str, ...]
    seed: int

    def to_dict(self) -> dict:
        result = asdict(self)
        return result


class SyntheticGenerator:
    """Creates small chains with true, false, unknown, and conflict queries."""

    predicates = ("calm", "bright", "kind", "young", "swift", "round", "quiet")

    def __init__(self, seed: int = 20261208):
        self.seed = seed
        self.rng = random.Random(seed)

    def generate_theory(self, theory_index: int, n_examples: int = 6) -> list[SyntheticExample]:
        theory_id = f"theory-{theory_index:06d}"
        entity = f"entity_{theory_index:06d}"
        auxiliary = f"aux_{theory_index:06d}"
        order = self.rng.sample(self.predicates, 5)
        support = Literal("supported", auxiliary)
        facts = (
            Literal(order[0], entity), support,
            Literal("irrelevant", f"distractor_{theory_index:06d}"),
        )
        rules = (
            Rule((Literal(order[0], entity),), Literal(order[1], entity), f"{theory_id}-r0"),
            Rule((Literal(order[1], entity),), Literal(order[2], entity), f"{theory_id}-r1"),
            Rule((Literal(order[2], entity), support), Literal(order[3], entity), f"{theory_id}-r2"),
            Rule((Literal("irrelevant", entity),), Literal(order[4], entity), f"{theory_id}-rd"),
        )
        queries = [
            Literal(order[0], entity),
            Literal(order[3], entity),
            Literal(order[0], entity, True),
            Literal(order[4], entity),
        ]
        # A local contradictory extension tests explicit conflict without explosion.
        conflict_rules = rules + (
            Rule((Literal(order[2], entity),), Literal(order[3], entity, True), f"{theory_id}-rc"),
        )
        variants = [(facts, rules, q) for q in queries] + [
            (facts, conflict_rules, Literal(order[3], entity)),
            (tuple(fact for fact in facts if fact != support), rules, Literal(order[3], entity)),
        ]
        examples = []
        for j, (fs, rs, query) in enumerate(variants[:n_examples]):
            result = ForwardChainer(fs, rs).verify(query)
            examples.append(
                SyntheticExample(
                    example_id=f"{theory_id}-e{j}", theory_id=theory_id,
                    split=assign_split(theory_id, self.seed), facts=fs, rules=rs, query=query,
                    label=result.status.value, proof=result.proof,
                    complement_proof=result.complement_proof, seed=self.seed,
                )
            )
        return examples

    def generate(self, n_theories: int, n_examples: int = 6) -> list[SyntheticExample]:
        return [e for i in range(n_theories) for e in self.generate_theory(i, n_examples)]

