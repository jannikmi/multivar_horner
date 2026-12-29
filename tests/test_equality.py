import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)

POLY_CLASSES = [
    MultivarPolynomial,
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
]
COEFFICIENTS = [1.0, 2.0, 3.0]
EXPONENTS = [[0, 0], [1, 2], [3, 1]]


@pytest.fixture(params=POLY_CLASSES)
def poly_class(request):
    return request.param


def build(poly_class, coefficients=COEFFICIENTS, exponents=EXPONENTS):
    return poly_class(coefficients, exponents, rectify_input=True)


def test_equal_polynomials(poly_class):
    poly, other = build(poly_class), build(poly_class)
    assert poly == other
    assert hash(poly) == hash(other)
    assert len({poly, other}) == 1


def test_different_coefficients(poly_class):
    poly, other = build(poly_class), build(poly_class, [1.0, 2.0, 4.0])
    assert poly != other
    assert len({poly, other}) == 2
    # cached instructions can be shared
    assert hash(poly) == hash(other)


def test_different_exponents(poly_class):
    assert build(poly_class) != build(poly_class, exponents=[[0, 0], [1, 2], [3, 2]])
    assert build(poly_class, [1.0], [[1]]) != build(poly_class, [1.0], [[1, 0]])


def test_different_amount_of_polynomials(poly_class):
    assert build(poly_class) != build(poly_class, [[c, c] for c in COEFFICIENTS])


def test_changed_coefficients(poly_class):
    poly = build(poly_class)
    changed = poly.change_coefficients([4.0, 5.0, 6.0], rectify_input=True)
    assert poly != changed
    assert changed == build(poly_class, [4.0, 5.0, 6.0])

    # the hash of an object must not change, otherwise it can not be found in sets any more
    polynomials = {poly}
    poly.change_coefficients([4.0, 5.0, 6.0], rectify_input=True, in_place=True)
    assert poly == changed
    assert poly in polynomials


def test_shape_of_assigned_coefficients_is_irrelevant(poly_class):
    poly = build(poly_class)
    poly.coefficients = np.array(COEFFICIENTS)
    assert poly == build(poly_class)


def test_different_classes():
    polynomials = [build(poly_class) for poly_class in POLY_CLASSES]
    for i, poly in enumerate(polynomials):
        assert poly != "polynomial"
        for other in polynomials[i + 1 :]:
            assert poly != other
            assert other != poly
