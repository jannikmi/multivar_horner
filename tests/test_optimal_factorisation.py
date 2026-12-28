import itertools
from functools import lru_cache

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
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


def construct_representations(exponents):
    """the canonical form, the heuristic and the optimal factorisation of a polynomial"""
    coefficients = np.ones(len(exponents))
    # the recipes provide the same count without having to compile C code
    kwargs = {"rectify_input": True, "keep_tree": True, "store_numpy_recipe": True}
    return (
        MultivarPolynomial(coefficients, exponents, rectify_input=True),
        HornerMultivarPolynomial(coefficients, exponents, **kwargs),
        HornerMultivarPolynomialOpt(coefficients, exponents, **kwargs),
    )


@pytest.mark.parametrize(
    "exponents, multiplications, num_ops",
    [
        # multiplications: every occurrence of a factor counts (minimised by the search)
        # num_ops: repeated factors are only computed once
        # order: canonical, heuristic, optimal
        # x_1 (1 + x_2 + x_1)
        (((1, 0), (1, 1), (2, 0)), (5, 3, 3), (5, 3, 3)),
        # x_1 (x_1 (x_2^2 + 1) + x_2^3) vs. x_1 (x_2^2 (x_2 + x_1) + x_1)
        (((1, 3), (2, 0), (2, 2)), (10, 7, 6), (10, 7, 6)),
        # x_1 (x_1 + x_2^2) + x_2^2 vs. x_2^2 (1 + x_1) + x_1^2
        (((0, 2), (1, 2), (2, 0)), (7, 6, 5), (7, 5, 5)),
        # x_1 (x_1^2 (x_2^3 + 1) + x_2^2) vs. x_1 (x_2^2 (1 + x_1^2 x_2) + x_1^2)
        (((1, 2), (3, 0), (3, 3)), (12, 8, 8), (12, 8, 7)),
        # reusing factors can make the heuristic factorisation cheaper:
        # x_1 (x_1 (x_2^2 + 1) + 1) + x_2^2 vs. x_2^2 (1 + x_1^2) + x_1 (1 + x_1)
        (((0, 2), (1, 0), (2, 0), (2, 2)), (9, 6, 6), (9, 5, 6)),
        # x_1^2 (x_1 + x_2^3) + x_2^3 vs. x_2^3 (1 + x_1^2) + x_1^3
        (((0, 3), (2, 3), (3, 0)), (11, 9, 8), (11, 7, 8)),
    ],
)
def test_exact_number_of_multiplications(
    exponents, multiplications, num_ops, monkeypatch, tmp_path
):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    canonical, heuristic, optimal = construct_representations(exponents)
    assert min_multiplications(exponents) == multiplications[-1]
    assert multiplications == (
        canonical.num_ops,
        count_multiplications(heuristic.factorisation_tree),
        count_multiplications(optimal.factorisation_tree),
    )
    assert num_ops == (canonical.num_ops, heuristic.num_ops, optimal.num_ops)


def test_optimality_holds_for_every_polynomial(monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    rng = np.random.default_rng(0)
    num_without_reuse = 0
    for _ in range(100):
        exponents = np.unique(rng.integers(0, 4, size=(5, 3)), axis=0)
        canonical, heuristic, optimal = construct_representations(exponents)
        heuristic_cost = count_multiplications(heuristic.factorisation_tree)
        optimal_cost = count_multiplications(optimal.factorisation_tree)
        minimum = min_multiplications(tuple(map(tuple, exponents.tolist())))
        assert optimal_cost == minimum
        assert optimal_cost <= heuristic_cost <= canonical.num_ops
        # reusing factors can only save multiplications
        assert optimal.num_ops <= optimal_cost
        assert heuristic.num_ops <= heuristic_cost
        if heuristic.num_ops == heuristic_cost:
            # without reuse in the heuristic factorisation the promise extends to num_ops
            num_without_reuse += 1
            assert optimal.num_ops <= heuristic.num_ops
    assert num_without_reuse > 0
