import itertools
from functools import lru_cache

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, HornerMultivarPolynomialOpt
from multivar_horner.classes import horner_poly
from multivar_horner.classes.factorisation import (
    HeuristicFactorisationRoot,
    OptimalFactorisationRoot,
)
from multivar_horner.classes.helpers import FactorContainer

# x_1 + x_1 x_2 + x_1 x_2^2 = x_1 (1 + x_2 (1 + x_2))
COEFFICIENTS = [1.0, 2.0, 3.0]
EXPONENTS = [[1, 0], [1, 1], [1, 2]]


def count_multiplications(node) -> int:
    """the cost minimised by the search: factors occurring more than once are counted every time"""
    if not node.has_children:
        return int(np.sum(node.exponents))
    child = node.get_child()
    cost = int(child.factor.exponent) + count_multiplications(child.node1_fact)
    if child.node2 is not None:
        cost += count_multiplications(child.node2)
    return cost


@lru_cache(maxsize=None)
def min_multiplications(monomials) -> int:
    """brute force search over all possible factorisations"""
    minimum = sum(map(sum, monomials))
    if len(monomials) == 1:
        return minimum
    for dim in range(len(monomials[0])):
        for exp in {m[dim] for m in monomials} - {0}:
            factorised = tuple(
                m[:dim] + (m[dim] - exp,) + m[dim + 1 :]
                for m in monomials
                if m[dim] >= exp
            )
            remaining = tuple(m for m in monomials if m[dim] < exp)
            cost = exp + min_multiplications(factorised)
            if remaining:
                cost += min_multiplications(remaining)
            minimum = min(minimum, cost)
    return minimum


@pytest.mark.parametrize(
    "dim, max_exp, num_monomials", [(2, 2, 3), (2, 2, 4), (3, 2, 4), (3, 3, 5)]
)
def test_search_finds_minimal_factorisation(dim, max_exp, num_monomials):
    all_monomials = list(itertools.product(range(max_exp + 1), repeat=dim))
    rng = np.random.default_rng(0)
    for _ in range(100):
        idxs = rng.choice(len(all_monomials), num_monomials, replace=False)
        monomials = tuple(all_monomials[i] for i in idxs)
        exponents = np.array(monomials, dtype=np.uint32)
        optimal = OptimalFactorisationRoot(exponents, FactorContainer())
        heuristic = HeuristicFactorisationRoot(exponents, FactorContainer())
        cost = count_multiplications(optimal)
        assert cost == min_multiplications(monomials), monomials
        assert cost == optimal.cost_estimate
        assert cost <= count_multiplications(heuristic)


@pytest.mark.parametrize(
    "poly_class, root_class",
    [
        (HornerMultivarPolynomial, HeuristicFactorisationRoot),
        (HornerMultivarPolynomialOpt, OptimalFactorisationRoot),
    ],
)
def test_factorisation_algorithm(poly_class, root_class, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    poly = poly_class(
        COEFFICIENTS,
        EXPONENTS,
        rectify_input=True,
        keep_tree=True,
        store_numpy_recipe=True,
    )
    assert type(poly.factorisation_tree) is root_class
    assert poly.num_ops == 3


def test_classes_do_not_share_cache_files(monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    x = np.array([2.0, 3.0])
    polys = [
        poly_class(
            COEFFICIENTS,
            EXPONENTS,
            rectify_input=True,
            store_c_instr=True,
            store_numpy_recipe=True,
        )
        for poly_class in (HornerMultivarPolynomial, HornerMultivarPolynomialOpt)
    ]
    for attribute in ("c_file", "c_file_compiled", "recipe_file"):
        paths = {getattr(poly, attribute) for poly in polys}
        assert len(paths) == 2
        assert all(path.exists() for path in paths)
    for poly in polys:
        assert poly._eval_c(x) == poly._eval_recipe(x, dtype=np.float64) == 68.0
