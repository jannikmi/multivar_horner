import numpy as np

from .constants import COMPLEX_DTYPE, FLOAT_DTYPE, UINT_DTYPE
from .typing_aliases import Coefficients, ComplexQueryPoint, Exponents


def to_numeric_array(
    values: object, name: str, dtype: type[np.generic] = FLOAT_DTYPE
) -> np.ndarray:
    """
    convert the input into a numeric array, but reject input which numpy would silently change (e.g. complex -> real)
    :param values: any array-like input, e.g. a (nested) python list
    :param name: the description of the values used in error messages
    :param dtype: the type to which the values are going to be converted
    :return: numpy array of real numbers (or complex numbers in the case of a complex dtype) of any precision
    """
    arr = np.asarray(values)
    if arr.dtype.kind == "O":
        # e.g. fractions or SymPy numbers. NOTE: numpy would convert None to NaN
        convert: type = float
        # NOTE: float() would parse strings and drop the imaginary part of numpy numbers
        rejected: tuple[type, ...] = (str, bytes, complex, np.complexfloating)
        if dtype is COMPLEX_DTYPE:
            convert, rejected = complex, (str, bytes)
        for value in arr.flat:
            if isinstance(value, rejected):
                raise TypeError(f"{name} must not be of {type(value)}")
        try:
            converted = [convert(value) for value in arr.flat]
        except OverflowError as exc:
            raise ValueError(f"{name} are too large: {exc}") from exc
        return np.array(converted, dtype=dtype).reshape(arr.shape)
    if arr.dtype.kind == "c" and dtype is not COMPLEX_DTYPE:
        raise TypeError(f"{name} must be real numbers, but have dtype {arr.dtype}")
    if arr.dtype.kind not in "biufc":
        raise TypeError(f"{name} must be numbers, but have dtype {arr.dtype}")
    return arr


def rectify_coefficients(coefficients: Coefficients, num_monomials: int) -> np.ndarray:
    """
    convert the input into a coefficient array with one row per monomial and one column per polynomial
    :param coefficients: possibly a (nested) python list of coefficients to be converted
    :param num_monomials: the amount of exponent vectors
    :return: the input converted into a numpy array of the appropriate data type
    """
    arr = to_numeric_array(coefficients, "coefficients").astype(FLOAT_DTYPE, copy=False)
    # exactly one coefficient per monomial: a single polynomial, independent of the shape (e.g. a row)
    if arr.ndim < 2 or arr.size == num_monomials:
        return arr.reshape(-1, 1)
    return arr


def rectify_construction_parameters(
    coefficients: Coefficients, exponents: Exponents
) -> tuple[np.ndarray, np.ndarray]:
    """
    convert the input into numpy arrays valid as input of AbstractPolynomial
    :param coefficients: possibly a python list of coefficients to be converted
    :param exponents: possibly a nested python list of exponents to be converted
    :return: the input converted into appropriate numpy data types
    """
    exponents_arr = to_numeric_array(exponents, "exponents")
    is_single_monomial = exponents_arr.ndim < 2
    exponents_arr = np.atleast_2d(exponents_arr)
    rectified_coefficients = rectify_coefficients(coefficients, len(exponents_arr))
    if is_single_monomial and len(rectified_coefficients) > 1:
        raise ValueError(
            "exponents must have the shape [M, N]: one row per monomial, one column per variable, "
            "e.g. [[0], [1], [2]] for a single variable"
        )
    if np.any(exponents_arr < 0):
        raise ValueError(
            "negative exponents are not allowed!"
            f"the conversion to {UINT_DTYPE} would turn negative values into very large values"
        )
    # NOTE: converting NaN or infinity causes a warning, but these values are rejected below
    with np.errstate(invalid="ignore"):
        rectified_exponents = exponents_arr.astype(UINT_DTYPE)
    if np.any(rectified_exponents != exponents_arr):
        raise ValueError(
            f"all exponents must be integers which can be represented by {UINT_DTYPE}. "
            "the conversion would change their values"
        )
    return rectified_coefficients, rectified_exponents


def rectify_query_point(
    x: ComplexQueryPoint, dtype: type[np.generic] = FLOAT_DTYPE
) -> np.ndarray:
    """
    convert the input into numpy ndarray valid as input to AbstractPolynomial.eval() or eval_complex()
    :param x: possibly a python list to be converted
    :param dtype: the required data type
    :return: the input converted into appropriate numpy data type
    """
    if isinstance(x, np.ndarray) and x.dtype.type is dtype and x.ndim > 0:
        # NOTE: skip any further operation in the usual case (speed)
        return x
    arr = to_numeric_array(x, "the coordinates of the query point x", dtype)
    return np.atleast_1d(arr.astype(dtype, copy=False))


def validate_coefficients(coefficients: object) -> np.ndarray:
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
    return coefficients


def validate_num_coefficients(coefficients: np.ndarray, num_monomials: int) -> None:
    if coefficients.shape[0] != num_monomials:
        raise ValueError(
            "there must be as many exponent vectors as coefficients: "
            f"expected {num_monomials} coefficients per polynomial "
            f"(shape [{num_monomials}, k]: one row per monomial, one column per polynomial), "
            f"but got shape {list(coefficients.shape)}"
        )


def _has_duplicate_exponents(exponents: np.ndarray) -> bool:
    # Preserve NumPy dispatch for subclasses, and the handling of empty rows.
    if type(exponents) is not np.ndarray or exponents.shape[1] == 0:
        return exponents.shape != np.unique(exponents, axis=0).shape
    rows, columns = exponents.shape
    if rows < 2:
        return False

    # Use each row as coordinates in a grid, without allocating the grid.
    # Add one as a Python integer: the largest uint32 is a valid exponent.
    shape = tuple(int(power) + 1 for power in exponents.max(axis=0))
    try:
        indices = np.ravel_multi_index(tuple(exponents.T), shape)
    except (ValueError, OverflowError):
        # Too many dimensions, or the grid size does not fit in np.intp.
        # Two rows of uint32 are equal exactly when all their bytes match.
        row_dtype = np.dtype((np.void, columns * exponents.itemsize))
        packed = np.ascontiguousarray(exponents).view(row_dtype)
        return np.unique(packed).size != rows

    indices.sort()
    return bool(np.any(indices[1:] == indices[:-1]))


def validate_construction_parameters(
    coefficients: object, exponents: object
) -> tuple[np.ndarray, np.ndarray]:
    validated_coefficients = validate_coefficients(coefficients)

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
    if _has_duplicate_exponents(exponents):
        raise ValueError("there must not be duplicate exponent vectors")
    validate_num_coefficients(validated_coefficients, exponents.shape[0])
    return validated_coefficients, exponents


def validate_query_point(
    x: object, dim: int, dtype: type[np.generic] = FLOAT_DTYPE
) -> np.ndarray:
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
    return x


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
