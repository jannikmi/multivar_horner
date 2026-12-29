import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
from multivar_horner.cache import CACHE_DIR_ENV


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
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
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
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    rng = np.random.default_rng(0)
    for _ in range(20):
        exponents = np.unique(rng.integers(0, 4, size=(5, 4)), axis=0)
        coefficients = rng.random(len(exponents))
        poly = poly_class(coefficients, exponents, rectify_input=True, keep_tree=True)
        poly._write_c_file(poly.c_file)
        num_ops_c = poly.num_ops
        poly._compile_recipes()
        assert poly.num_ops == num_ops_c


def test_num_ops_of_cached_recipe(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    args = ([1.0], [[1, 1, 1]])
    for _ in range(2):
        poly = HornerMultivarPolynomial(*args, store_numpy_recipe=True)
        assert poly.num_ops == 3


@pytest.mark.parametrize(
    "poly_class",
    [MultivarPolynomial, HornerMultivarPolynomial, HornerMultivarPolynomialOpt],
)
def test_num_ops_exceeds_uint32(poly_class, monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    max_exponent = np.iinfo(np.uint32).max
    poly = poly_class([1.0], [[max_exponent, max_exponent]])
    assert poly.num_ops == 2 * int(max_exponent)
    if isinstance(poly, HornerMultivarPolynomial):
        poly._compile_recipes()
        assert poly.num_ops == 2 * int(max_exponent)
