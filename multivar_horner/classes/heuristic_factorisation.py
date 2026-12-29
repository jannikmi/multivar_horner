"""heuristic (greedy) search for a good factorisation"""

from typing import Optional, Tuple

import numpy as np

from multivar_horner.classes.factorisation_data import (
    FactorisedNode,
    Node,
    ScalarFactor,
)
from multivar_horner.classes.factorisation_processing import create_polynomial_node


def find_heuristic_factorisation(exponents: np.ndarray) -> Node:
    """finds a good factorisation by iteratively factoring out the most commonly used factor

    Args:
        exponents: the exponents of all monomials with shape (num_monomials, dim)
    """
    return _factorise(exponents, np.arange(len(exponents)))


def choose_most_common_factor(exponents: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    Returns:
        the dimension and the exponent of the scalar factor which is contained in the most monomials
        or None if there is nothing to factorise
        NOTE: the lowest dimension is being picked if multiple factors are equally common
    """
    if len(exponents) <= 1:
        return None
    # the smallest exponent of a variable is contained in all monomials depending on this variable
    # -> no other exponent of the same variable can be more common
    usage = np.count_nonzero(exponents, axis=0)
    dim = int(np.argmax(usage))  # the first maximum
    if usage[dim] == 0:
        return None
    exponents_dim = exponents[:, dim]
    return dim, int(exponents_dim[exponents_dim > 0].min())


def _factorise(exponents: np.ndarray, coefficient_idxs: np.ndarray) -> Node:
    option = choose_most_common_factor(exponents)
    if option is None:
        return create_polynomial_node(exponents, coefficient_idxs)

    dim, exponent = option
    contains_factor = exponents[:, dim] >= exponent
    # NOTE: indexing with a mask creates a copy
    factorised_exponents = exponents[contains_factor]
    factorised_exponents[:, dim] -= exponent
    remaining = ~contains_factor
    return FactorisedNode(
        factor=ScalarFactor(dim, exponent),
        factorised=_factorise(factorised_exponents, coefficient_idxs[contains_factor]),
        remainder=(
            _factorise(exponents[remaining], coefficient_idxs[remaining])
            if remaining.any()
            else None
        ),
    )
