"""properties which every factorisation must fulfil, independent of the heuristic and the implementation

NOTE: do not compare with specific factorisations here, there are many valid ones for each polynomial
"""

import itertools
import math

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    HornerMultivarPolynomialStochastic,
    MultivarPolynomial,
)
from multivar_horner.constants import FLOAT_DTYPE

SPECIAL_CASES = [
    [[0, 0]],  # constant
    [[0, 3, 0]],  # single monomial, unused variables
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # no common factors
    [[1, 3], [2, 0], [2, 2]],  # tie between x_1 and x_2^2
    [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]],  # README example
]


def sample_exponents(dim, max_exp, num_monomials, num_samples):
    all_monomials = np.array(list(itertools.product(range(max_exp + 1), repeat=dim)))
    rng = np.random.default_rng(0)
    return [
        all_monomials[rng.choice(len(all_monomials), num_monomials, replace=False)]
        for _ in range(num_samples)
    ]


SMALL = SPECIAL_CASES + sample_exponents(3, 3, 5, num_samples=10)
# too large for the optimal search
LARGE = sample_exponents(2, 5, 20, num_samples=5) + sample_exponents(
    4, 4, 40, num_samples=5
)

every_factorisation = pytest.mark.parametrize(
    "poly_class, exponents",
    [(HornerMultivarPolynomial, exponents) for exponents in SMALL + LARGE]
    + [(HornerMultivarPolynomialStochastic, exponents) for exponents in SMALL + LARGE]
    + [(HornerMultivarPolynomialOpt, exponents) for exponents in SMALL],
)


def construct(poly_class, coefficients, exponents):
    return poly_class(
        coefficients,
        exponents,
        rectify_input=True,
        store_c_instr=True,
        store_numpy_recipe=True,
    )


def evaluate(poly, x):
    """the results of both evaluation methods"""
    x = np.array(x, dtype=FLOAT_DTYPE)
    return poly._eval_c(x), poly._eval_recipe(x, dtype=FLOAT_DTYPE)


@every_factorisation
def test_expands_to_the_original_monomials(poly_class, exponents):
    """every coefficient gets multiplied with exactly the factors of its monomial

    With x_d = 2^(b^d) and b > all exponents, the value of a monomial is 2^n, where the
    digits of n in base b are the exponents. Powers of two are exact floating point numbers.
    -> the value identifies the monomial without rounding errors
    """
    exponents = np.array(exponents)
    num_monomials, dim = exponents.shape
    base = int(exponents.max()) + 1
    weights = [base**d for d in range(dim)]
    assert base**dim < 1024, "the values exceed the range of double precision"
    x = [2.0**weight for weight in weights]

    poly = construct(poly_class, np.ones(num_monomials), exponents)
    for i, monomial in enumerate(exponents.tolist()):
        # select a single monomial
        coefficients = np.eye(num_monomials)[i]
        poly.change_coefficients(coefficients, rectify_input=True, in_place=True)
        for value in evaluate(poly, x):
            assert math.log2(value) == np.dot(monomial, weights)


@every_factorisation
def test_sums_up_all_monomials(poly_class, exponents):
    """exact comparison of the value of the entire polynomial, using small integers"""
    exponents = np.array(exponents)
    num_monomials, dim = exponents.shape
    coefficients = [(-1) ** i * (i + 1) for i in range(num_monomials)]
    x = [2, -3, 5, -1][:dim]
    terms = [
        c * math.prod(x_d**exp for x_d, exp in zip(x, monomial))
        for c, monomial in zip(coefficients, exponents.tolist())
    ]
    assert sum(map(abs, terms)) < 2**53, "the values cannot be represented exactly"

    poly = construct(poly_class, coefficients, exponents)
    assert evaluate(poly, x) == (sum(terms), sum(terms))


@every_factorisation
def test_requires_at_most_the_operations_of_the_canonical_form(poly_class, exponents):
    coefficients = np.ones(len(exponents))
    canonical = MultivarPolynomial(coefficients, exponents, rectify_input=True)
    poly = construct(poly_class, coefficients, exponents)
    assert poly.num_ops <= canonical.num_ops
