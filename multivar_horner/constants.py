from typing import Final

import numpy

ID_MULT: Final = False
ID_ADD: Final = True  # ATTENTION: is being used in helpers_fcts_numba.py/eval_recipe()

# numba is expecting certain data types (static typing):
UINT_DTYPE: Final = numpy.uint32  # u4 =  4byte unsigned integer
FLOAT_DTYPE: Final = numpy.float64  # f8 =  8byte float, default
# Complex number, represented by two double-precision floats
COMPLEX_DTYPE: Final = numpy.cdouble

DEFAULT_PICKLE_FILE_NAME: Final = "multivar_polynomial.pickle"

# format of the string representations
DEFAULT_COEFF_FMT_STR: Final = "{:.2}"
DEFAULT_FACTOR_FMT_STR: Final = "x_{dim}^{exp}"
