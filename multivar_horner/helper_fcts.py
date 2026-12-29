from typing import Type

import numpy as np

from .global_settings import FLOAT_DTYPE, UINT_DTYPE


def rectify_coefficients(coefficients, num_monomials: int):
    """
    convert the input into a coefficient array with one row per monomial and one column per polynomial
    :param coefficients: possibly a (nested) python list of coefficients to be converted
    :param num_monomials: the amount of exponent vectors
    :return: the input converted into a numpy array of the appropriate data type
    """
    arr = np.asarray(coefficients, dtype=FLOAT_DTYPE)
    # exactly one coefficient per monomial: a single polynomial, independent of the shape (e.g. a row)
    if arr.ndim < 2 or arr.size == num_monomials:
        return arr.reshape(-1, 1)
    return arr


def rectify_construction_parameters(coefficients, exponents):
    """
    convert the input into numpy arrays valid as input of AbstractPolynomial
    :param coefficients: possibly a python list of coefficients to be converted
    :param exponents: possibly a nested python list of exponents to be converted
     ATTENTION: when converting to unsigned integer, negative integers become large!
    :return: the input converted into appropriate numpy data types
    """
    exponents = np.atleast_2d(exponents)
    rectified_coefficients = rectify_coefficients(coefficients, len(exponents))
    if np.any(exponents < 0):
        raise ValueError(
            "negative exponents are not allowed!"
            f"the conversion to {UINT_DTYPE} would turn negative values into very large values"
        )
    # NOTE: converting NaN or infinity causes a warning, but these values are rejected below
    with np.errstate(invalid="ignore"):
        rectified_exponents = exponents.astype(UINT_DTYPE)
    if np.any(rectified_exponents != exponents):
        raise ValueError(
            f"all exponents must be integers which can be represented by {UINT_DTYPE}. "
            "the conversion would change their values"
        )
    return rectified_coefficients, rectified_exponents


def rectify_query_point(x, dtype=FLOAT_DTYPE):
    """
    convert the input into numpy ndarray valid as input to AbstractPolynomial.eval()
    :param x: possibly a python list to be converted
    :return: the input converted into appropriate numpy data type
    """
    rectified_x = np.atleast_1d(np.asarray(x, dtype=dtype))
    return rectified_x


def validate_coefficients(coefficients) -> None:
    if not isinstance(coefficients, np.ndarray):
        raise TypeError("coefficients must be given as numpy.ndarray")
    if coefficients.dtype.type is not FLOAT_DTYPE:
        raise TypeError(
            f"coefficients must have dtype {FLOAT_DTYPE} but have dtype {coefficients.dtype.type}"
        )
    if len(coefficients.shape) != 2 or coefficients.shape[1] < 1:
        raise ValueError(
            "coefficients must be given as a [M, 1] or [M, k] ndarray with k >= 1"
        )
    if coefficients.shape[0] == 0:
        raise ValueError("there must be at least one coefficient")

    # NOTE: "0 coefficients" are allowed because coefficients should be changeable!


def validate_num_coefficients(coefficients: np.ndarray, num_monomials: int) -> None:
    if coefficients.shape[0] != num_monomials:
        raise ValueError(
            "there must be as many exponent vectors as coefficients: "
            f"expected {num_monomials} coefficients per polynomial "
            f"(shape [{num_monomials}, k]: one row per monomial, one column per polynomial), "
            f"but got shape {list(coefficients.shape)}"
        )


def validate_construction_parameters(
    coefficients: np.ndarray, exponents: np.ndarray
) -> None:
    validate_coefficients(coefficients)

    if not isinstance(exponents, np.ndarray):
        raise TypeError("exponents must be given as numpy.ndarray")
    if exponents.dtype.type is not UINT_DTYPE:
        # NOTE: this also ensures non negative exponents
        # value check is being done in rectification fct
        raise TypeError(f"exponents must have dtype {UINT_DTYPE}")
    if len(exponents.shape) != 2:
        raise ValueError(
            "exponents must be given as a [M, N] ndarray (a list of exponent vectors)"
        )
    if np.any(exponents < 0):
        raise ValueError("exponents must not be negative")
    if exponents.shape != np.unique(exponents, axis=0).shape:
        raise ValueError("there must not be duplicate exponent vectors")
    validate_num_coefficients(coefficients, exponents.shape[0])


def validate_query_point(x: np.ndarray, dim: int, dtype: Type = FLOAT_DTYPE) -> None:
    """validates a single query point or multiple query points (= rows of x)"""
    if not isinstance(x, np.ndarray):
        raise TypeError("the query point x  must be given as numpy.ndarray")
    if x.dtype.type is not dtype:
        raise TypeError(f"the query point x must have dtype {dtype}")
    if x.ndim not in (1, 2):
        raise ValueError(
            "the query point x must be given as a ndarray of shape [N] "
            "(or [num_points, N] for multiple query points)"
        )
    if x.shape[-1] != dim:
        raise ValueError(
            f"the query point x does not have the required dimensionality {dim}"
        )


def join_representations(representations: list[str]) -> str:
    """:return: the string representation of a single or of multiple polynomials"""
    if len(representations) == 1:
        return representations[0]
    return "[" + ", ".join(representations) + "]"


def to_numba_compatible(x: np.ndarray) -> np.ndarray:
    """copies arrays not supported by the just in time compiled functions

    their signatures only accept writeable and aligned arrays with native byte order
    """
    if x.flags.behaved and x.dtype.isnative:
        return x
    return np.array(x, dtype=x.dtype.newbyteorder("="))


def drop_single_axes(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    """drops the axis of a single query point or polynomial from values of shape [num_points, num_polynomials]"""
    if x.ndim == 1:
        return values[0]
    return values[:, 0] if values.shape[1] == 1 else values
