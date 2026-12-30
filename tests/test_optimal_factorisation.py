import itertools
from functools import lru_cache

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes.factorisation_data import MonomialFactor, PolynomialNode
from multivar_horner.classes.factorisation_processing import count_tree_ops
from multivar_horner.classes.heuristic_factorisation import find_heuristic_factorisation
from multivar_horner.classes.optimal_factorisation import find_optimal_factorisation
from multivar_horner.classes.optimal_factorisation import (
    find_optimal_factorisation_with_reuse,
)

# x_1 + x_1 x_2 + x_1 x_2^2 = x_1 (1 + x_2 (1 + x_2))
COEFFICIENTS = [1.0, 2.0, 3.0]
EXPONENTS = [[1, 0], [1, 1], [1, 2]]


def count_multiplications(node) -> int:
    """the cost minimised by the search: factors occurring more than once are counted every time"""
    if isinstance(node, PolynomialNode):
        factors = [m.factor for m in node.monomials if m.factor is not None]
        return sum(
            scalar.exponent
            for f in factors
            for scalar in (f.scalar_factors if isinstance(f, MonomialFactor) else [f])
        )
    cost = node.factor.exponent + count_multiplications(node.factorised)
    if node.remainder is not None:
        cost += count_multiplications(node.remainder)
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
        optimal = find_optimal_factorisation(exponents)
        heuristic = find_heuristic_factorisation(exponents)
        cost = count_multiplications(optimal)
        assert cost == min_multiplications(monomials), monomials
        assert cost <= count_multiplications(heuristic)


@pytest.mark.parametrize(
    "poly_class, find_factorisation",
    [
        (HornerMultivarPolynomial, find_heuristic_factorisation),
        (HornerMultivarPolynomialOpt, find_optimal_factorisation_with_reuse),
    ],
)
def test_factorisation_algorithm(poly_class, find_factorisation, monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    poly = poly_class(
        COEFFICIENTS,
        EXPONENTS,
        rectify_input=True,
        keep_tree=True,
        store_numpy_recipe=True,
    )
    assert poly.factorisation_tree == find_factorisation(poly.exponents)
    assert poly.num_ops == 3


def test_classes_do_not_share_cache_files(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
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
    "exponents, num_canonical, num_optimal",
    [
        # x_1 (1 + x_2 + x_1)
        (((1, 0), (1, 1), (2, 0)), 5, 3),
        # x_1 (x_2^2 (x_2 + x_1) + x_1)
        (((1, 3), (2, 0), (2, 2)), 10, 6),
        # x_2^2 (1 + x_1) + x_1^2
        (((0, 2), (1, 2), (2, 0)), 7, 5),
        # x_1 (x_2^2 (1 + x_1^2 x_2) + x_1^2)
        (((1, 2), (3, 0), (3, 3)), 12, 8),
        # x_2^2 (1 + x_1^2) + x_1 (1 + x_1)
        (((0, 2), (1, 0), (2, 0), (2, 2)), 9, 6),
        # x_2^3 (1 + x_1^2) + x_1^3
        (((0, 3), (2, 3), (3, 0)), 11, 8),
    ],
)
def test_exact_number_of_multiplications(
    exponents, num_canonical, num_optimal, monkeypatch, tmp_path
):
    """every occurrence of a factor counts (minimised by the search)

    NOTE: only the minimum is well-defined. The heuristic may change, and equally good
    factorisations can differ in num_ops, since repeated factors are only computed once.
    """
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    canonical, heuristic, optimal = construct_representations(exponents)
    heuristic_cost = count_multiplications(heuristic.factorisation_tree)
    optimal_cost = count_multiplications(
        find_optimal_factorisation(np.asarray(exponents))
    )
    assert canonical.num_ops == num_canonical
    assert min_multiplications(exponents) == optimal_cost == num_optimal
    assert optimal_cost <= heuristic_cost <= canonical.num_ops
    assert heuristic.num_ops <= heuristic_cost
    assert optimal.num_ops <= optimal_cost


def test_optimality_holds_for_every_polynomial(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    rng = np.random.default_rng(0)
    num_without_reuse = 0
    for _ in range(100):
        exponents = np.unique(rng.integers(0, 4, size=(5, 3)), axis=0)
        canonical, heuristic, optimal = construct_representations(exponents)
        heuristic_cost = count_multiplications(heuristic.factorisation_tree)
        search_tree = find_optimal_factorisation(exponents)
        optimal_cost = count_multiplications(search_tree)
        minimum = min_multiplications(tuple(map(tuple, exponents.tolist())))
        assert optimal_cost == minimum
        assert optimal_cost <= heuristic_cost <= canonical.num_ops
        assert optimal.num_ops == count_tree_ops(optimal.factorisation_tree)
        assert optimal.num_ops <= heuristic.num_ops
        assert heuristic.num_ops <= heuristic_cost
        num_without_reuse += int(heuristic.num_ops == heuristic_cost)
    assert num_without_reuse > 0


def test_optimal_class_uses_default_only_when_reuse_is_strictly_better(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    example = np.array([[0, 1], [0, 2], [2, 0], [2, 2]], dtype=np.uint32)
    search_tree = find_optimal_factorisation(example)
    default_tree = find_heuristic_factorisation(example)
    chosen_tree = find_optimal_factorisation_with_reuse(example)
    assert count_tree_ops(default_tree) == 5
    assert count_tree_ops(search_tree) == 6
    assert chosen_tree == default_tree

    tied = np.array(EXPONENTS, dtype=np.uint32)
    search_tree = find_optimal_factorisation(tied)
    default_tree = find_heuristic_factorisation(tied)
    assert count_tree_ops(default_tree) == count_tree_ops(search_tree)
    assert find_optimal_factorisation_with_reuse(tied) == search_tree


@pytest.mark.parametrize("backend", ["recipe", "c"])
def test_reuse_fallback_preserves_evaluation(backend, monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / backend))
    exponents = np.array([[0, 1], [0, 2], [2, 0], [2, 2]], dtype=np.uint32)
    coefficients = np.ones(4)
    kwargs = {
        "rectify_input": True,
        "store_c_instr": backend == "c",
        "store_numpy_recipe": backend == "recipe",
    }
    default = HornerMultivarPolynomial(coefficients, exponents, **kwargs)
    optimal = HornerMultivarPolynomialOpt(coefficients, exponents, **kwargs)
    point = np.array([2.0, 3.0])
    if backend == "c":
        default_value = default._eval_c(point)
        optimal_value = optimal._eval_c(point)
    else:
        default_value = default._eval_recipe(point, dtype=np.float64)
        optimal_value = optimal._eval_recipe(point, dtype=np.float64)
    assert optimal.num_ops == 5
    assert optimal_value == default_value == 52.0


def test_optimal_class_never_costs_more_than_default_for_random_polynomials(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    rng = np.random.default_rng(213)
    search_wins = 0
    for _ in range(300):
        exponents = np.unique(rng.integers(0, 4, size=(rng.integers(2, 7), 3)), axis=0)
        coefficients = rng.normal(size=len(exponents))
        default = HornerMultivarPolynomial(
            coefficients, exponents, rectify_input=True, store_numpy_recipe=True
        )
        optimal = HornerMultivarPolynomialOpt(
            coefficients,
            exponents,
            rectify_input=True,
            keep_tree=True,
            store_numpy_recipe=True,
        )
        search_tree = find_optimal_factorisation(exponents)
        expected_num_ops = min(count_tree_ops(search_tree), default.num_ops)
        assert optimal.num_ops == expected_num_ops
        search_wins += int(count_tree_ops(search_tree) < default.num_ops)
        point = rng.normal(size=3)
        assert np.allclose(
            optimal._eval_recipe(point, dtype=np.float64),
            default._eval_recipe(point, dtype=np.float64),
        )
    assert search_wins > 0
