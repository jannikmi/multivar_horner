import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.global_settings import UINT_DTYPE

POLY_CLASSES = [MultivarPolynomial, HornerMultivarPolynomial]


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
@pytest.mark.parametrize("exponent", [1.5, 1e-9, np.nan, np.inf, 2**32, 2.0**32])
def test_exponents_changed_by_the_conversion_are_rejected(poly_class, exponent):
    with pytest.raises(ValueError, match="exponents must be integers"):
        poly_class([1.0, 2.0], [[0, 0], [exponent, 2]], rectify_input=True)


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
@pytest.mark.parametrize("dtype", [float, np.float32, int, np.int8, np.uint64])
def test_integer_exponents_of_any_type_are_converted(poly_class, dtype):
    exponents = np.array([[0, 0], [3, 2]], dtype=dtype)
    poly = poly_class([1.0, 2.0], exponents, rectify_input=True)
    assert poly.exponents.dtype == UINT_DTYPE
    assert poly.exponents.tolist() == [[0, 0], [3, 2]]
    assert poly(np.array([2.0, 3.0])) == 145.0


def test_largest_possible_exponent_is_accepted():
    poly = MultivarPolynomial([1.0], [[2**32 - 1]], rectify_input=True)
    assert poly.exponents.tolist() == [[2**32 - 1]]
