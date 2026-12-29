import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)


@pytest.mark.parametrize(
    "poly_class",
    [MultivarPolynomial, HornerMultivarPolynomial, HornerMultivarPolynomialOpt],
)
@pytest.mark.parametrize(
    "exponents, unused, total, euclidean, maximal",
    [
        ([[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]], [], 4, np.sqrt(10), 3),
        ([[0, 3, 0, 4], [0, 0, 0, 5], [0, 2, 0, 0]], [0, 2], 7, 5.0, 5),
        ([[0, 0]], [0, 1], 0, 0.0, 0),
    ],
)
def test_degrees_and_unused_variables(
    poly_class, exponents, unused, total, euclidean, maximal
):
    poly = poly_class(np.ones(len(exponents)), exponents, rectify_input=True)
    assert poly.unused_variables.tolist() == unused
    assert poly.total_degree == total
    assert poly.euclidean_degree == pytest.approx(euclidean)
    assert poly.maximal_degree == maximal
    # the type hints promise Python integers instead of NumPy integers
    for value in (poly.total_degree, poly.maximal_degree, poly.num_ops):
        assert isinstance(value, int)
