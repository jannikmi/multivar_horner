"""search for a factorisation with the minimal amount of multiplications"""

from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from multivar_horner.classes.factorisation_data import (
    FactorisedNode,
    Node,
    ScalarFactor,
)
from multivar_horner.classes.factorisation_processing import (
    create_polynomial_node,
    count_tree_ops,
)
from multivar_horner.classes.heuristic_factorisation import find_heuristic_factorisation

# the exponent vectors of all monomials of a polynomial
# NOTE: hashable, in contrast to numpy arrays, and faster for the small polynomials this search is feasible for
Exponents = Tuple[Tuple[int, ...], ...]


class Solution(NamedTuple):
    """an optimal way of evaluating a polynomial

    Attributes:
        num_multiplications: the minimal amount of multiplications
        factor: the first factor to factor out. None if the polynomial should not be factorised any further
    """

    num_multiplications: int
    factor: Optional[ScalarFactor]


# NOTE: the optimal factorisation of a polynomial does not depend on the polynomial it is a part of.
# Factoring out the same factors in a different order leads to identical polynomials -> solve them only once
Solutions = Dict[Exponents, Solution]


def find_optimal_factorisation(exponents: np.ndarray) -> Node:
    """finds a factorisation with the minimal amount of multiplications by trying all reasonable factorisations

    NOTE: every occurrence of a factor is being counted, even though equal factors are only being computed once
    NOTE: the required time and memory grow exponentially with the size of the polynomial

    Args:
        exponents: the exponents of all monomials with shape (num_monomials, dim)
    """
    exponent_tuples = tuple(map(tuple, exponents.tolist()))
    solutions: Solutions = {}
    _solve(exponent_tuples, solutions)
    return _build_tree(exponent_tuples, tuple(range(len(exponent_tuples))), solutions)


def find_optimal_factorisation_with_reuse(exponents: np.ndarray) -> Node:
    """keep the search result unless the default tree needs fewer actual multiplications"""
    optimal = find_optimal_factorisation(exponents)
    heuristic = find_heuristic_factorisation(exponents)
    if count_tree_ops(heuristic) < count_tree_ops(optimal):
        return heuristic
    return optimal


def _solve(exponents: Exponents, solutions: Solutions) -> int:
    """stores the solution of the polynomial and all required sub problems, returns the amount of multiplications"""
    if exponents in solutions:
        return solutions[exponents].num_multiplications

    # multiplying every coefficient with all of its variables
    best = Solution(sum(map(sum, exponents)), None)
    # the most promising options first in order to be able to skip as many of the others as possible
    options: List[Tuple[int, int, ScalarFactor, Exponents, Exponents]] = []
    for factor in _get_options(exponents):
        factorised, remainder = _factor_out(factor, exponents)
        bound = _get_lower_bound(factorised) + _get_lower_bound(remainder)
        bound += factor.exponent
        options.append((bound, len(options), factor, factorised, remainder))
    options.sort()

    for bound, _, factor, factorised, remainder in options:
        if bound >= best.num_multiplications:
            break  # none of the remaining options can be better
        cost = factor.exponent + _solve(factorised, solutions)
        if cost + _get_lower_bound(remainder) >= best.num_multiplications:
            continue
        if remainder:
            cost += _solve(remainder, solutions)
        if cost < best.num_multiplications:
            best = Solution(cost, factor)

    solutions[exponents] = best
    return best.num_multiplications


def _get_options(exponents: Exponents) -> List[ScalarFactor]:
    """
    Returns:
        all scalar factors contained in at least two monomials
        NOTE: factoring out a factor of a single monomial does not save any multiplications
    """
    options = []
    for dim, exponents_dim in enumerate(zip(*exponents)):
        descending = sorted(exponents_dim, reverse=True)
        # all exponents up to the second largest are contained in at least two monomials
        options += [
            ScalarFactor(dim, exponent)
            for exponent in sorted(set(descending[1:]))
            if exponent > 0
        ]
    return options


def _factor_out(
    factor: ScalarFactor, exponents: Exponents
) -> Tuple[Exponents, Exponents]:
    """
    Returns:
        the monomials containing the factor after factoring it out and the remaining monomials
    """
    dim, exponent = factor.dimension, factor.exponent
    factorised = tuple(
        (*monomial[:dim], monomial[dim] - exponent, *monomial[dim + 1 :])
        for monomial in exponents
        if monomial[dim] >= exponent
    )
    remainder = tuple(monomial for monomial in exponents if monomial[dim] < exponent)
    return factorised, remainder


def _get_lower_bound(exponents: Exponents) -> int:
    """
    Returns:
        an amount of multiplications which is certainly required, independent of the factorisation:
        every variable has to be multiplied at least as often as its highest exponent
    """
    return sum(map(max, zip(*exponents)))


def _build_tree(
    exponents: Exponents, coefficient_idxs: Tuple[int, ...], solutions: Solutions
) -> Node:
    factor = solutions[exponents].factor
    if factor is None:
        return create_polynomial_node(np.array(exponents), np.array(coefficient_idxs))

    factorised, remainder = _factor_out(factor, exponents)
    contains_factor = [m[factor.dimension] >= factor.exponent for m in exponents]
    idxs_factorised = tuple(
        idx for idx, contained in zip(coefficient_idxs, contains_factor) if contained
    )
    idxs_remainder = tuple(
        idx
        for idx, contained in zip(coefficient_idxs, contains_factor)
        if not contained
    )
    return FactorisedNode(
        factor=factor,
        factorised=_build_tree(factorised, idxs_factorised, solutions),
        remainder=(
            _build_tree(remainder, idxs_remainder, solutions) if remainder else None
        ),
    )
