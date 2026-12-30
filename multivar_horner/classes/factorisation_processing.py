"""functions for processing factorisations, independent of how they have been found

find a factorisation -> collect the factors -> assign the addresses -> generate the instructions (C or recipe)
"""

from typing import Dict, Iterator, List, Tuple

import numpy as np

from multivar_horner.classes.factorisation_data import (
    Factor,
    FactorisedNode,
    Factors,
    Monomial,
    MonomialFactor,
    Node,
    PolynomialNode,
    ScalarFactor,
)
from multivar_horner.constants import ID_ADD, ID_MULT

Addresses = Dict[Factor, int]
# target address, source address, operation
# ID_MULT: coefficients[target] *= factors[source]
# ID_ADD: coefficients[target] += coefficients[source]
TreeInstruction = Tuple[int, int, bool]


def create_polynomial_node(
    exponents: np.ndarray, coefficient_idxs: np.ndarray
) -> PolynomialNode:
    """represents the monomials with the given exponents without factorising them"""
    monomials = []
    for idx, exponent_vector in zip(coefficient_idxs.tolist(), exponents.tolist()):
        scalars = tuple(
            ScalarFactor(dim, exp) for dim, exp in enumerate(exponent_vector) if exp > 0
        )
        if len(scalars) == 0:
            monomials.append(Monomial(idx, None))
        elif len(scalars) == 1:
            monomials.append(Monomial(idx, scalars[0]))
        else:
            monomials.append(Monomial(idx, MonomialFactor(scalars)))
    return PolynomialNode(tuple(monomials))


def collect_factors(tree: Node) -> Factors:
    """collects all unique factors in the order of their first appearance"""
    # NOTE: dictionaries retain the insertion order, in contrast to sets
    scalar_factors: Dict[ScalarFactor, None] = {}
    monomial_factors: Dict[MonomialFactor, None] = {}
    for factor in _iterate_factors(tree):
        if isinstance(factor, MonomialFactor):
            scalar_factors.update(dict.fromkeys(factor.scalar_factors))
            monomial_factors[factor] = None
        else:
            scalar_factors[factor] = None
    return Factors(tuple(scalar_factors), tuple(monomial_factors))


def count_tree_ops(tree: Node) -> int:
    """count multiplications needed to evaluate a tree, computing equal factors once"""
    factors = collect_factors(tree)
    scalar_ops = sum(factor.exponent - 1 for factor in factors.scalar_factors)
    monomial_ops = sum(
        len(factor.scalar_factors) - 1 for factor in factors.monomial_factors
    )

    def count_node_ops(node: Node) -> int:
        if isinstance(node, PolynomialNode):
            return sum(monomial.factor is not None for monomial in node.monomials)
        return (
            1
            + count_node_ops(node.factorised)
            + (count_node_ops(node.remainder) if node.remainder is not None else 0)
        )

    return scalar_ops + monomial_ops + count_node_ops(tree)


def _iterate_factors(node: Node) -> Iterator[Factor]:
    if isinstance(node, PolynomialNode):
        for monomial in node.monomials:
            if monomial.factor is not None:
                yield monomial.factor
        return
    yield node.factor
    yield from _iterate_factors(node.factorised)
    if node.remainder is not None:
        yield from _iterate_factors(node.remainder)


def assign_addresses(factors: Factors, first_address: int) -> Addresses:
    """assigns consecutive addresses for storing the values of the factors, beginning with the scalar factors"""
    all_factors: List[Factor] = [*factors.scalar_factors, *factors.monomial_factors]
    return {factor: first_address + i for i, factor in enumerate(all_factors)}


def get_root_address(node: Node) -> int:
    """the address of the coefficient which gets overwritten with the value of the polynomial"""
    while isinstance(node, FactorisedNode):
        node = node.factorised
    return node.monomials[0].coefficient_idx


def compile_factors(
    factors: Factors, addresses: Addresses
) -> Tuple[
    List[Tuple[int, int]], List[Tuple[int, int, int]], List[Tuple[int, int, int]]
]:
    """generates the recipes for computing the values of all factors

    Returns:
        copy_recipe: (target, dimension) for scalar factors with exponent 1, which do not require any computation
        scalar_recipe: (target, dimension, exponent) for all other scalar factors
        monomial_recipe: (target, source1, source2) for every multiplication of two factors
    """
    copy_recipe = []
    scalar_recipe = []
    monomial_recipe = []
    for scalar in factors.scalar_factors:
        target = addresses[scalar]
        if scalar.exponent == 1:
            copy_recipe.append((target, scalar.dimension))
        else:
            scalar_recipe.append((target, scalar.dimension, scalar.exponent))
    for monomial in factors.monomial_factors:
        target = addresses[monomial]
        source1, *others = (addresses[scalar] for scalar in monomial.scalar_factors)
        for source2 in others:
            monomial_recipe.append((target, source1, source2))
            source1 = target  # continue with the previously computed value
    return copy_recipe, scalar_recipe, monomial_recipe


def compile_tree(tree: Node, addresses: Addresses) -> List[TreeInstruction]:
    """generates the instructions for evaluating the tree, based on the computed values of all factors

    The value of every coefficient is only being used once.
    -> its address can be reused for storing intermediary results
    """
    instructions: List[TreeInstruction] = []
    _compile_node(tree, addresses, instructions)
    return instructions


def _compile_node(
    node: Node, addresses: Addresses, instructions: List[TreeInstruction]
) -> int:
    """appends the instructions of the node and returns the address of its value"""
    if isinstance(node, FactorisedNode):
        # NOTE: sub trees have to be evaluated before their values can be used
        target = _compile_node(node.factorised, addresses, instructions)
        instructions.append((target, addresses[node.factor], ID_MULT))
        if node.remainder is not None:
            source = _compile_node(node.remainder, addresses, instructions)
            instructions.append((target, source, ID_ADD))
        return target

    target = node.monomials[0].coefficient_idx
    for i, monomial in enumerate(node.monomials):
        idx = monomial.coefficient_idx
        if monomial.factor is not None:
            instructions.append((idx, addresses[monomial.factor], ID_MULT))
        if i > 0:
            instructions.append((target, idx, ID_ADD))
    return target


def get_representation(tree: Node, coefficients: List[str], factor_fmt_str: str) -> str:
    """
    Args:
        tree: the factorisation to represent
        coefficients: the representations of all coefficients
        factor_fmt_str: the format of scalar factors with the fields "dim" and "exp"
    """

    def represent_scalar(factor: ScalarFactor) -> str:
        # NOTE: variable numbering starts with 1: x_1, x_2, ...
        return factor_fmt_str.format(dim=factor.dimension + 1, exp=factor.exponent)

    def represent_monomial(monomial: Monomial) -> str:
        factor = monomial.factor
        if factor is None:
            scalars: Tuple[ScalarFactor, ...] = ()
        elif isinstance(factor, MonomialFactor):
            scalars = factor.scalar_factors
        else:
            scalars = (factor,)
        parts = [
            coefficients[monomial.coefficient_idx],
            *map(represent_scalar, scalars),
        ]
        return " ".join(parts)

    def represent(node: Node) -> str:
        if isinstance(node, PolynomialNode):
            return " + ".join(map(represent_monomial, node.monomials))
        representation = (
            f"{represent_scalar(node.factor)} ({represent(node.factorised)})"
        )
        if node.remainder is not None:
            representation += f" + {represent(node.remainder)}"
        return representation

    return represent(tree)
