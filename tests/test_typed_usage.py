"""usage of the public API which type checkers must accept or reject

NOTE: the mypy pre-commit hook also checks this file, unlike the other tests.
mypy only checks functions with type annotations.
"""
# mypy: warn-unused-ignores

from fractions import Fraction
from pathlib import Path
from typing import List, Union, assert_type

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    HornerMultivarPolynomialStochastic,
    MultivarPolynomial,
)

# NOTE: the inferred types are `list[int]` and `list[list[int]]`
COEFFICIENTS = [5, 1]
EXPONENTS = [[0, 0], [3, 1]]
MIXED_NUMBERS: List[Union[float, Fraction]] = [Fraction(5), 1.0]


def test_accepted_construction_input() -> None:
    polynomials = [
        HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS),
        HornerMultivarPolynomial((5.0, 1.0), ((0, 0), (3, 1))),
        HornerMultivarPolynomial([Fraction(5), Fraction(1)], EXPONENTS),
        HornerMultivarPolynomial([[Fraction(5)], [Fraction(1)]], EXPONENTS),
        HornerMultivarPolynomial(MIXED_NUMBERS, EXPONENTS),
        HornerMultivarPolynomial([Fraction(5), 1], EXPONENTS),
        HornerMultivarPolynomial([[5.0], [1]], [[0.0, 0], [3, 1]]),
        HornerMultivarPolynomial(
            COEFFICIENTS, [[Fraction(0), Fraction(0)], [Fraction(3), Fraction(1)]]
        ),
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
    # literals with mixed types
    assert np.all(polynomial([[2.0, 1], [2, 1]]) == 13.0)
    assert np.all(polynomial([np.array(point), [2.0, 1]]) == 13.0)
    assert np.all(polynomial.eval_complex([[2.0 + 0.0j, 1], [2, 1.0]]) == 13.0)
    assert polynomial.eval_complex(point) == 13.0
    assert polynomial.eval_complex((2.0 + 0.0j, 1.0 + 0.0j)) == 13.0


def test_accepted_scalar_query_points() -> None:
    polynomial = HornerMultivarPolynomial(COEFFICIENTS, [[0], [3]])
    assert polynomial(2) == 13.0
    assert polynomial(Fraction(2)) == 13.0
    assert polynomial.eval_complex(2.0 + 0.0j) == 13.0


# NOTE: mypy reports ignored errors which do not exist -> fails if the types accept this input
def test_rejected_input() -> None:
    with pytest.raises(TypeError):
        HornerMultivarPolynomial("51", EXPONENTS)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        HornerMultivarPolynomial(["5", "1"], EXPONENTS)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        HornerMultivarPolynomial([5.0j, 1.0], EXPONENTS)  # type: ignore[list-item]
    with pytest.raises(TypeError):
        HornerMultivarPolynomial(COEFFICIENTS, [["0", "0"], ["3", "1"]])  # type: ignore[list-item]
    polynomial = HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS)
    with pytest.raises(ValueError):
        polynomial.change_coefficients(5.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        polynomial("21")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        polynomial([2.0j, 1.0])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        polynomial.eval_complex("21")  # type: ignore[arg-type]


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

    stoch = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=20, seed=0
    )
    stoch_changed = stoch.change_coefficients([1, 2])
    stoch_deriv = stoch.get_partial_derivative(1)
    stoch_grad = stoch.get_gradient()
    assert_type(stoch_changed, HornerMultivarPolynomialStochastic)
    assert_type(stoch_deriv, HornerMultivarPolynomialStochastic)
    assert_type(stoch_grad, List[HornerMultivarPolynomialStochastic])
    for stoch_poly in [stoch_changed, stoch_deriv, *stoch_grad]:
        assert type(stoch_poly) is HornerMultivarPolynomialStochastic


def test_attributes_are_python_integers() -> None:
    for polynomial in (
        MultivarPolynomial(COEFFICIENTS, EXPONENTS),
        HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS),
        HornerMultivarPolynomialOpt(COEFFICIENTS, EXPONENTS),
        HornerMultivarPolynomialStochastic(COEFFICIENTS, EXPONENTS),
    ):
        assert isinstance(polynomial.total_degree, int)
        assert isinstance(polynomial.maximal_degree, int)
        assert isinstance(polynomial.num_ops, int)
