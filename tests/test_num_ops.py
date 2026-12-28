import pickle

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
from multivar_horner.classes import horner_poly


@pytest.mark.parametrize(
    "exponents, num_ops",
    [
        ([[0, 0, 0]], 0),
        ([[1, 0, 0]], 1),  # c x_1
        ([[0, 0, 0], [3, 0, 0]], 3),  # c_1 + c_2 x_1^3
        ([[1, 1, 1]], 3),  # c x_1 x_2 x_3
        ([[2, 3, 1]], 6),
        ([[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]], 7),  # README example
    ],
)
def test_num_ops_counts_multiplications(exponents, num_ops, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    coefficients = np.arange(1.0, len(exponents) + 1)
    poly = HornerMultivarPolynomial(
        coefficients, exponents, rectify_input=True, store_c_instr=True, keep_tree=True
    )
    assert poly.num_ops == num_ops
    poly._compile_recipes()
    assert poly.num_ops == num_ops


@pytest.mark.parametrize(
    "poly_class", [HornerMultivarPolynomial, HornerMultivarPolynomialOpt]
)
def test_num_ops_independent_of_evaluation_method(poly_class, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    rng = np.random.default_rng(0)
    for _ in range(20):
        exponents = np.unique(rng.integers(0, 4, size=(5, 4)), axis=0)
        coefficients = rng.random(len(exponents))
        poly = poly_class(coefficients, exponents, rectify_input=True, keep_tree=True)
        poly._write_c_file()
        num_ops_c = poly.num_ops
        poly._compile_recipes()
        assert poly.num_ops == num_ops_c


def test_num_ops_of_cached_recipe_is_recomputed(monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    args = ([1.0], [[1, 1, 1]])
    poly = HornerMultivarPolynomial(*args, rectify_input=True, store_numpy_recipe=True)
    recipe, _, *rest = pickle.loads(poly.recipe_file.read_bytes())
    poly.recipe_file.write_bytes(pickle.dumps((recipe, 2, *rest)))
    reused = HornerMultivarPolynomial(
        *args, rectify_input=True, store_numpy_recipe=True
    )
    assert reused.num_ops == 3


def test_factorisations_do_not_need_more_operations(monkeypatch, tmp_path):
    """compare the canonical form, the heuristic and the optimal factorisation

    NOTE: the optimal factorisation can have a higher ``num_ops`` than the heuristic one,
    since the search does not consider that repeated factors are only computed once.
    ``test_optimal_factorisation.py`` compares the cost which is actually being minimised.
    """
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    # the recipes provide the same count without having to compile C code
    kwargs = {"rectify_input": True, "store_numpy_recipe": True}
    rng = np.random.default_rng(0)
    num_ops = []
    for _ in range(100):
        exponents = np.unique(rng.integers(0, 4, size=(6, 3)), axis=0)
        coefficients = np.ones(len(exponents))
        canonical = MultivarPolynomial(coefficients, exponents, rectify_input=True)
        heuristic = HornerMultivarPolynomial(coefficients, exponents, **kwargs)
        optimal = HornerMultivarPolynomialOpt(coefficients, exponents, **kwargs)
        assert heuristic.num_ops <= canonical.num_ops
        assert optimal.num_ops <= canonical.num_ops
        num_ops.append((canonical.num_ops, heuristic.num_ops, optimal.num_ops))
    canonical_mean, heuristic_mean, optimal_mean = np.mean(num_ops, axis=0)
    assert optimal_mean < heuristic_mean < canonical_mean
