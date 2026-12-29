from pathlib import Path
from typing import List, Union

import numpy

ID_MULT = False
ID_ADD = True  # ATTENTION: is being used in helpers_fcts_numba.py/eval_recipe()

# numba is expecting certain data types (static typing):
# INT_DTYPE = numpy.int64  # i8 =  8byte integer
UINT_DTYPE = numpy.uint32  # u4 =  4byte unsigned integer
FLOAT_DTYPE = numpy.float64  # f8 =  8byte float, default
# FLOAT_DTYPE = numpy.float128 # high precision for numerical tests, also disable jit compilation
COMPLEX_DTYPE = (
    numpy.cdouble
)  # Complex number, represented by two double-precision floats
BOOL_DTYPE = bool

# python typing
TYPE_COEFFICIENTS = Union[numpy.ndarray, List[float], List[List[float]]]
# a single query point or multiple query points
TYPE_QUERY = Union[numpy.ndarray, List[float], List[List[float]]]
TYPE_2D_INT = Union[numpy.ndarray, List[List[int]]]

DEFAULT_PICKLE_FILE_NAME = "multivar_polynomial.pickle"

# format of the string representations
DEFAULT_COEFF_FMT_STR = "{:.2}"
DEFAULT_FACTOR_FMT_STR = "x_{dim}^{exp}"

DEBUG = False
# DEBUG = True
PATH2CACHE = Path(__file__).parent.parent / "__pycache__"
PATH2CACHE.mkdir(exist_ok=True)
