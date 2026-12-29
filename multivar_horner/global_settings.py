from fractions import Fraction
from typing import Protocol, Sequence, Union

import numpy

ID_MULT = False
ID_ADD = True  # ATTENTION: is being used in helpers_fcts_numba.py/eval_recipe()

# numba is expecting certain data types (static typing):
# INT_DTYPE = numpy.int64  # i8 =  8byte integer
UINT_DTYPE = numpy.uint32  # u4 =  4byte unsigned integer
FLOAT_DTYPE = numpy.float64  # f8 =  8byte float, default
COMPLEX_DTYPE = (
    numpy.cdouble
)  # Complex number, represented by two double-precision floats
BOOL_DTYPE = bool


class SupportsArray(Protocol):
    """numpy arrays and objects which can be converted into one, e.g. of pandas"""

    def __array__(self) -> numpy.ndarray:
        """converts the object into a numpy array"""


# python typing of the accepted input
# NOTE: `numpy.typing.ArrayLike` also includes strings and complex numbers, but no fractions
TYPE_REAL = Union[float, Fraction, numpy.integer, numpy.floating]
TYPE_COMPLEX = Union[TYPE_REAL, complex, numpy.complexfloating]
# NOTE: a union of multiple sequence types would not work for literals with mixed types, e.g. [[0.5, 1], [2, 3]].
# mypy then infers `list[object]`
TYPE_COEFFICIENTS = Union[
    SupportsArray, Sequence[Union[TYPE_REAL, SupportsArray, Sequence[TYPE_REAL]]]
]
# exponents given as floats are accepted if they are integers, e.g. 2.0
TYPE_EXPONENTS = TYPE_COEFFICIENTS
# a single query point or multiple query points. A number is a query point of a univariate polynomial
TYPE_QUERY = Union[TYPE_REAL, TYPE_COEFFICIENTS]
TYPE_COMPLEX_QUERY = Union[
    TYPE_COMPLEX,
    SupportsArray,
    Sequence[Union[TYPE_COMPLEX, SupportsArray, Sequence[TYPE_COMPLEX]]],
]

DEFAULT_PICKLE_FILE_NAME = "multivar_polynomial.pickle"

# format of the string representations
DEFAULT_COEFF_FMT_STR = "{:.2}"
DEFAULT_FACTOR_FMT_STR = "x_{dim}^{exp}"

DEBUG = False
# DEBUG = True
