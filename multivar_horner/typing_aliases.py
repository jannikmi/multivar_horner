"""type aliases of the accepted input

NOTE: ``numpy.typing.ArrayLike`` also includes strings and complex numbers, but no fractions
"""

from fractions import Fraction
from typing import Protocol, Sequence, TypeAlias, Union

import numpy


class SupportsArray(Protocol):
    """numpy arrays and objects which can be converted into one, e.g. of pandas"""

    def __array__(self) -> numpy.ndarray:
        """converts the object into a numpy array"""


RealScalar: TypeAlias = Union[float, Fraction, numpy.integer, numpy.floating]
ComplexScalar: TypeAlias = Union[RealScalar, complex, numpy.complexfloating]
# NOTE: a union of multiple sequence types would not work for literals with mixed types, e.g. [[0.5, 1], [2, 3]].
# mypy then infers `list[object]`
Coefficients: TypeAlias = Union[
    SupportsArray, Sequence[Union[RealScalar, SupportsArray, Sequence[RealScalar]]]
]
# exponents given as floats are accepted if they are integers, e.g. 2.0
Exponents: TypeAlias = Coefficients
# a single query point or multiple query points. A number is a query point of a univariate polynomial
QueryPoint: TypeAlias = Union[RealScalar, Coefficients]
ComplexQueryPoint: TypeAlias = Union[
    ComplexScalar,
    SupportsArray,
    Sequence[Union[ComplexScalar, SupportsArray, Sequence[ComplexScalar]]],
]
