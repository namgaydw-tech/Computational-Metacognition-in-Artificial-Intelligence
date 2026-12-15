"""Construct the declared evidence states used by the Phase IV policy trials."""

from verification import Literal


def inputs(index):
    entity = f"Neril{index}"
    base = Literal("dax", entity)
    query = Literal("wug", entity)
    mode = index % 4
    prefix = f"If {entity} is dax, then {entity} is wug."
    available = mode in (0, 1)
    known = [base if mode == 0 else query.complement()] if available else []
    if mode == 0:
        prefix += f" {entity} is dax."
    elif mode == 1:
        prefix += f" {entity} is not wug."
    else:
        prefix += f" {entity} is quiet."
    return entity, base, query, prefix, known, available
