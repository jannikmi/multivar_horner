"""usage of the public API which type checkers must accept

NOTE: the mypy pre-commit hook also checks this file, unlike the other tests.
mypy only checks functions with type annotations.
"""

from fractions import Fraction
from pathlib import Path
from typing import List, Union, assert_type

import numpy as np

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)

# NOTE: the inferred types are `list[int]` and `list[list[int]]`
COEFFICIENTS = [5, 1]
EXPONENTS = [[0, 0], [3, 1]]


def test_accepted_construction_input() -> None:
    polynomials = [
        HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS),
        HornerMultivarPolynomial((5.0, 1.0), ((0, 0), (3, 1))),
        HornerMultivarPolynomial([Fraction(5), Fraction(1)], EXPONENTS),
        HornerMultivarPolynomial([[Fraction(5)], [Fraction(1)]], EXPONENTS),
        HornerMultivarPolynomial(np.array(COEFFICIENTS), np.array(EXPONENTS)),
        HornerMultivarPolynomial(COEFFICIENTS, [np.array([0, 0]), np.array([3, 1])]),
    ]
    for polynomial in polynomials:
        assert polynomial([2.0, 1.0]) == 13.0


def test_accepted_query_points() -> None:
    polynomial = MultivarPolynomial(COEFFICIENTS, EXPONENTS)
    point = [2, 1]
    assert polynomial(point) == 13.0
    assert polynomial((2.0, 1.0)) == 13.0
    assert polynomial([Fraction(2), Fraction(1)]) == 13.0
    assert polynomial.eval(np.array(point)) == 13.0
    assert np.all(polynomial([np.array(point), np.array(point)]) == 13.0)
    assert polynomial.eval_complex(point) == 13.0
    assert polynomial.eval_complex((2.0 + 0.0j, 1.0 + 0.0j)) == 13.0


def test_return_types() -> None:
    polynomial = HornerMultivarPolynomialOpt(COEFFICIENTS, EXPONENTS)
    assert_type(polynomial([2, 1]), Union[float, np.ndarray])
    assert_type(polynomial.eval_complex([2, 1]), Union[complex, np.ndarray])
    assert_type(polynomial.c_file_compiled, Path)

    # the class of the polynomial is preserved
    changed = polynomial.change_coefficients([1, 2])
    derivative = polynomial.get_partial_derivative(1)
    gradient = polynomial.get_gradient()
    assert_type(changed, HornerMultivarPolynomialOpt)
    assert_type(derivative, HornerMultivarPolynomialOpt)
    assert_type(gradient, List[HornerMultivarPolynomialOpt])
    for new_polynomial in [changed, derivative, *gradient]:
        assert type(new_polynomial) is HornerMultivarPolynomialOpt


def test_attributes_are_python_integers() -> None:
    for polynomial in (
        MultivarPolynomial(COEFFICIENTS, EXPONENTS),
        HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS),
        HornerMultivarPolynomialOpt(COEFFICIENTS, EXPONENTS),
    ):
        assert isinstance(polynomial.total_degree, int)
        assert isinstance(polynomial.maximal_degree, int)
        assert isinstance(polynomial.num_ops, int)
