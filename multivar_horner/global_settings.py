from fractions import Fraction
from typing import Sequence, Union

import numpy
from numpy.typing import ArrayLike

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

# python typing of the accepted input
# NOTE: fractions are converted as well, but are not included in ArrayLike
TYPE_COEFFICIENTS = Union[ArrayLike, Sequence[Fraction], Sequence[Sequence[Fraction]]]
# a single query point or multiple query points
TYPE_QUERY = TYPE_COEFFICIENTS
TYPE_COMPLEX_QUERY = TYPE_QUERY
TYPE_2D_INT = ArrayLike

DEFAULT_PICKLE_FILE_NAME = "multivar_polynomial.pickle"

# format of the string representations
DEFAULT_COEFF_FMT_STR = "{:.2}"
DEFAULT_FACTOR_FMT_STR = "x_{dim}^{exp}"

DEBUG = False
# DEBUG = True
