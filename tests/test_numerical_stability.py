"""Compares the evaluation results with an exact ground truth.

``scripts/numerical_stability.py`` evaluates many more and larger polynomials.
"""

from fractions import Fraction

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.global_settings import FLOAT_DTYPE
from tests.helpers import (
    all_possible_exponents,
    eval_exact,
    max_rounding_error,
    numerical_error,
)

NUM_POINTS = 5
FLOAT_INFO = np.finfo(FLOAT_DTYPE)


def rnd_exponents(rng, dim, max_degree, num_monomials):
    exponents = all_possible_exponents(dim, max_degree)
    return rng.permutation(exponents)[:num_monomials]


def rnd_magnitudes(rng, max_exponent, size):
    """:return: numbers with random signs and magnitudes between 10^-max_exponent and 10^max_exponent"""
    return rng.choice([-1.0, 1.0], size) * 10 ** rng.uniform(
        -max_exponent, max_exponent, size
    )


def check_all_evaluations(coefficients, exponents, points):
    """the error of every evaluation method must not exceed the limit"""
    points = np.asarray(points, dtype=FLOAT_DTYPE)
    poly = MultivarPolynomial(coefficients, exponents, rectify_input=True)
    poly_horner = HornerMultivarPolynomial(coefficients, exponents, rectify_input=True)
    methods = {
        "canonical": poly.eval,
        "horner C": poly_horner._eval_c,
        "horner recipe": lambda x: poly_horner._eval_recipe(x, dtype=FLOAT_DTYPE),
    }
    ground_truth = [eval_exact(x, poly.coefficients, exponents) for x in points]
    for name, evaluate in methods.items():
        single = [evaluate(x) for x in points]
        for mode, values in (("single", single), ("many", evaluate(points))):
            for x, value, (expected, magnitude) in zip(points, values, ground_truth):
                error = numerical_error(value, expected)
                limit = max_rounding_error(poly, magnitude)
                assert error <= limit, (
                    f"{name} ({mode}): p({x}) = {value}, expected {float(expected)}, "
                    f"error {float(error):.2e} > {float(limit):.2e}"
                )


def test_exact_evaluation():
    # with 64-bit floats: 1e16 + 1 == 1e16
    exponents = [[0, 0], [1, 0], [0, 2]]
    value, magnitude = eval_exact([1e16, -2.0], [1.0, 1.0, -2.5e15], exponents)
    assert value == 1
    assert magnitude == 2 * 10**16 + 1
    # 0.1 is not exactly representable
    value, _ = eval_exact([0.1], [1.0], [[2]])
    assert value == Fraction(0.1) ** 2 != Fraction(0.1**2)


def test_limit_detects_small_deviations():
    # the limit must be strict enough to be meaningful
    rng = np.random.default_rng(0)
    exponents = rnd_exponents(rng, 3, 3, 30)
    coefficients = rng.uniform(-1, 1, 30)
    x = rng.uniform(-1, 1, 3)
    poly = MultivarPolynomial(coefficients, exponents, rectify_input=True)
    expected, magnitude = eval_exact(x, coefficients, exponents)
    deviating_value = poly.eval(x) + 1e-13 * float(magnitude)
    assert numerical_error(deviating_value, expected) > max_rounding_error(
        poly, magnitude
    )


@pytest.mark.parametrize(
    "dim, max_degree, num_monomials",
    [(1, 1, 2), (1, 7, 8), (2, 7, 40), (3, 5, 100), (5, 3, 300), (5, 7, 1000)],
)
def test_random_polynomials(dim, max_degree, num_monomials):
    rng = np.random.default_rng([dim, max_degree, num_monomials])
    exponents = rnd_exponents(rng, dim, max_degree, num_monomials)
    coefficients = rng.uniform(-1, 1, num_monomials)
    check_all_evaluations(
        coefficients, exponents, rng.uniform(-1, 1, (NUM_POINTS, dim))
    )


@pytest.mark.parametrize("max_degree", [5, 12, 20])
def test_ill_conditioned(max_degree):
    # (x - 1)^n close to its root: the terms cancel out almost completely
    coefficients = np.polynomial.polynomial.polyfromroots(np.ones(max_degree))
    exponents = np.arange(max_degree + 1).reshape(-1, 1)
    points = [[1.0], [1.0 + 1e-3], [1.0 - 1e-3], [1.0 + FLOAT_INFO.eps]]
    check_all_evaluations(coefficients, exponents, points)


@pytest.mark.parametrize("coeff_exponent, x_exponent", [(100, 0), (0, 10), (100, 10)])
def test_extreme_magnitudes(coeff_exponent, x_exponent):
    # NOTE: no product of a coefficient and factors can overflow or underflow:
    # at most 100 + 3 dimensions * degree 5 * 10 = 250 orders of magnitude
    rng = np.random.default_rng([coeff_exponent, x_exponent])
    exponents = rnd_exponents(rng, 3, 5, 60)
    coefficients = rnd_magnitudes(rng, coeff_exponent, 60)
    points = rnd_magnitudes(rng, x_exponent, (NUM_POINTS, 3))
    points[0, 0] = 0.0
    check_all_evaluations(coefficients, exponents, points)


@pytest.mark.parametrize(
    "coefficients, points",
    [
        # the largest and the smallest (subnormal) numbers
        ([FLOAT_INFO.max, -FLOAT_INFO.max, 1.0], [[1.0, 1.0], [0.5, -0.5]]),
        ([FLOAT_INFO.smallest_subnormal] * 3, [[1.0, 1.0], [-1.0, 1.0]]),
        ([1.0, 1.0, 1.0], [[FLOAT_INFO.max, 0.0], [0.0, FLOAT_INFO.max]]),
        # the products underflow, but are negligible in comparison to the constant
        ([1.0, 1.0, 1.0], [[FLOAT_INFO.smallest_subnormal] * 2, [1e-200, -1e-200]]),
        ([0.0, 0.0, 0.0], [[FLOAT_INFO.max, 1.0]]),
    ],
    ids=["max-coeff", "subnormal-coeff", "max-x", "underflow", "zero-coeff"],
)
def test_limits_of_the_data_type(coefficients, points):
    # c_0 + c_1 x_1 + c_2 x_1 x_2
    check_all_evaluations(coefficients, [[0, 0], [1, 0], [1, 1]], points)


def test_overflow():
    # the exact value 1e400 is not representable
    args = ([1.0, 1.0], [[0], [2]])
    x = np.array([1e200])
    poly_horner = HornerMultivarPolynomial(*args, rectify_input=True)
    with np.errstate(over="ignore"):
        assert MultivarPolynomial(*args, rectify_input=True).eval(x) == np.inf
        assert poly_horner._eval_c(x) == np.inf
        assert poly_horner._eval_recipe(x, dtype=FLOAT_DTYPE) == np.inf
