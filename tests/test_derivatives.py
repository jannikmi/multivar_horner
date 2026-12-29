import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    HornerMultivarPolynomialStochastic,
    MultivarPolynomial,
)

POLY_CLASSES = [
    MultivarPolynomial,
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    HornerMultivarPolynomialStochastic,
]


def reference_gradient(coefficients, exponents, x):
    """differentiate every monomial separately"""
    gradient = np.zeros(len(x))
    for coefficient, exponent_vector in zip(coefficients, exponents):
        for dim, exp in enumerate(exponent_vector):
            if exp > 0:
                derived = np.array(exponent_vector)
                derived[dim] -= 1
                gradient[dim] += coefficient * exp * np.prod(x**derived)
    return gradient


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
def test_gradient_of_random_polynomials(poly_class):
    rng = np.random.default_rng(0)
    for _ in range(10):
        exponents = np.unique(rng.integers(0, 4, size=(5, 3)), axis=0)
        coefficients = rng.uniform(-1, 1, len(exponents))
        x = rng.uniform(-2, 2, 3)
        poly = poly_class(coefficients, exponents, rectify_input=True)
        gradient = poly.get_gradient()
        assert all(type(derivative) is poly_class for derivative in gradient)
        for derivative in gradient:
            num_monomials = derivative.num_monomials
            assert derivative.coefficients.shape == (num_monomials, 1)
            assert derivative.exponents.shape == (num_monomials, poly.dim)
        np.testing.assert_allclose(
            [derivative(x) for derivative in gradient],
            reference_gradient(coefficients, exponents, x),
            rtol=1e-10,
            atol=1e-10,
        )
        # the original polynomial must not be modified
        np.testing.assert_array_equal(poly.exponents, exponents)
        np.testing.assert_array_equal(poly.coefficients.flatten(), coefficients)


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
@pytest.mark.parametrize("i", [-1, 0, 3])
def test_invalid_dimension_is_rejected(poly_class, i):
    poly = poly_class([1.0, 2.0], [[1, 0], [0, 2]], rectify_input=True)
    with pytest.raises(ValueError, match="invalid dimension"):
        poly.get_partial_derivative(i)


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
@pytest.mark.parametrize(
    "exponents, expected",
    [
        ([[3, 0], [0, 0]], [12.0, 0.0]),  # x_1^3 + 1
        ([[0, 0]], [0.0, 0.0]),  # constant
    ],
)
def test_derivative_of_unused_variable_is_zero(poly_class, exponents, expected):
    poly = poly_class(np.ones(len(exponents)), exponents, rectify_input=True)
    gradient = poly.get_gradient(compute_representation=True)
    assert [d(np.array([2.0, 3.0])) for d in gradient] == expected
    assert all(d.dim == poly.dim for d in gradient)
    x_complex = np.array([2.0 + 0.0j, 3.0 + 1.0j])
    assert [d.eval_complex(x_complex) for d in gradient] == expected
