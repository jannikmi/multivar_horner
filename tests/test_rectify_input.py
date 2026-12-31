from fractions import Fraction

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.constants import UINT_DTYPE
from multivar_horner.helper_fcts import rectify_query_point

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


@pytest.mark.parametrize(
    "rows",
    [
        [[3], [0], [2**32 - 1]],
        [[2, 0], [0, 1], [1, 0]],
        # The first two rows would collide if the flat index wrapped at 2**64.
        [[0, 0, 0], [1, 0, 0], [0, 2**32 - 1, 2**32 - 1]],
        [[0] * 100, [1] + [0] * 99, [0] * 99 + [1]],
    ],
)
def test_duplicate_exponents(rows):
    # A non-contiguous view, including on the large-exponent fallback.
    exponents = np.repeat(np.array(rows, dtype=UINT_DTYPE), 2, axis=1)[:, ::2]
    exponents.flags.writeable = False
    poly = MultivarPolynomial(np.ones((len(rows), 1)), exponents, rectify_input=False)
    np.testing.assert_array_equal(poly.exponents, rows)
    with pytest.raises(
        ValueError, match="^there must not be duplicate exponent vectors$"
    ):
        MultivarPolynomial(np.ones(len(rows) + 1), [*rows, rows[0]])


def test_duplicate_exponents_in_array_subclass():
    class ColumnCountArray(np.ndarray):
        def __len__(self):
            return self.shape[1]

    exponents = np.array([[1], [0], [1]], dtype=UINT_DTYPE).view(ColumnCountArray)
    with pytest.raises(ValueError, match="duplicate exponent vectors"):
        MultivarPolynomial(np.ones((3, 1)), exponents, rectify_input=False)


COEFFICIENTS = [5, 1, 2, 3]
EXPONENTS = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]
POINT = [-2, 3, 1]


@pytest.fixture(params=POLY_CLASSES)
def poly(request):
    return request.param(COEFFICIENTS, EXPONENTS)


def test_lists_are_accepted_by_default(poly):
    assert poly.coefficients.dtype == np.float64
    assert poly.coefficients.shape == (4, 1)
    assert poly.exponents.dtype == UINT_DTYPE
    assert poly(POINT) == poly.eval(POINT) == -29.0
    assert poly([POINT, [1, 1, 1]]).tolist() == [-29.0, 11.0]
    assert poly.eval_complex(POINT) == pytest.approx(-29.0)
    assert poly.eval_complex([1j, 1, 1]) == pytest.approx(3 + 2j)
    changed = poly.change_coefficients([1, 0, 0, 0])
    assert changed(POINT) == 1.0


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
def test_nested_lists_represent_multiple_polynomials(poly_class):
    poly = poly_class([[1, 2], [3, 4], [5, 6]], [[0], [1], [2]])
    assert poly.num_polynomials == 2
    assert poly([2]).tolist() == [27.0, 34.0]


@pytest.mark.parametrize("dtype", [int, np.int8, np.uint64, np.float32, bool, object])
def test_real_numbers_of_any_type_are_accepted(poly, dtype):
    x = np.ones(3, dtype=dtype)
    assert poly(x) == 11.0
    assert poly.eval_complex(x) == 11.0
    changed = poly.change_coefficients(np.ones(4, dtype=dtype))
    assert changed(x) == 4.0


def test_fractions_are_accepted(poly):
    changed = poly.change_coefficients([Fraction(1, 2), 0, 0, 0])
    assert changed([Fraction(1, 3), 1, 1]) == 0.5


def test_scalar_query_point_of_univariate_polynomial():
    assert HornerMultivarPolynomial([1, 2], [[0], [1]])(3) == 7.0


COMPLEX_VALUES = [1j, 1, 1, 1]


@pytest.mark.parametrize(
    "values",
    [
        COMPLEX_VALUES,
        np.array(COMPLEX_VALUES),
        np.array(COMPLEX_VALUES, dtype=object),
        [np.complex128(1 + 2j), Fraction(1, 2), 1, 1],
        ["1", "2", "3", "4"],
        np.array(["1", "2", "3", "4"], dtype=object),
        [b"1", Fraction(1, 2), 1, 1],
        [None, 1, 1, 1],
        None,
    ],
)
def test_values_which_are_no_real_numbers_are_rejected(poly, values):
    with pytest.raises(TypeError):
        poly.change_coefficients(values)
    with pytest.raises(TypeError):
        type(poly)(values, EXPONENTS)
    with pytest.raises(TypeError):
        type(poly)([1.0], [values])
    with pytest.raises(TypeError):
        poly(values if values is None else values[:3])


def test_invalid_complex_query_points_are_rejected(poly):
    for x in (None, [None, 1, 1], ["1", "2", "3"], ["1j", Fraction(1, 2), 1]):
        with pytest.raises(TypeError):
            poly.eval_complex(x)


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
def test_too_large_numbers_are_rejected(poly_class):
    with pytest.raises(ValueError, match="exponents are too large"):
        poly_class([1], [[10**400]])
    with pytest.raises(ValueError, match="coefficients are too large"):
        poly_class([10**400], [[1]])


@pytest.mark.parametrize("poly_class", POLY_CLASSES)
def test_one_dimensional_exponents_represent_a_single_monomial(poly_class):
    assert poly_class([2], [0, 1, 2])([5, 3, 2]) == 24.0
    with pytest.raises(ValueError, match="one row per monomial"):
        poly_class([1, 2, 3], [0, 1, 2])


def test_valid_query_points_are_not_copied():
    x = np.ones((2, 3))
    assert rectify_query_point(x) is x
    x = x.astype(np.complex128)
    assert rectify_query_point(x, np.complex128) is x


def test_conversion_can_be_disabled(poly):
    with pytest.raises(TypeError):
        type(poly)(COEFFICIENTS, EXPONENTS, rectify_input=False)
    with pytest.raises(TypeError):
        poly.change_coefficients(COEFFICIENTS, rectify_input=False)
    with pytest.raises(TypeError):
        poly(POINT, rectify_input=False)
    with pytest.raises(TypeError):
        poly.eval_complex(np.ones(3), rectify_input=False)
