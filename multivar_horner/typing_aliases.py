"""type aliases of the accepted input

NOTE: ``numpy.typing.ArrayLike`` also includes strings and complex numbers, but no fractions
"""

from collections.abc import Sequence
from fractions import Fraction
from typing import Protocol, TypeAlias

import numpy


class SupportsArray(Protocol):
    """numpy arrays and objects which can be converted into one, e.g. of pandas"""

    def __array__(self) -> numpy.ndarray:
        """converts the object into a numpy array"""


RealScalar: TypeAlias = float | Fraction | numpy.integer | numpy.floating
ComplexScalar: TypeAlias = RealScalar | complex | numpy.complexfloating
# NOTE: a union of multiple sequence types would not work for literals with mixed types, e.g. [[0.5, 1], [2, 3]].
# mypy then infers `list[object]`
Coefficients: TypeAlias = (
    SupportsArray | Sequence[RealScalar | SupportsArray | Sequence[RealScalar]]
)
# exponents given as floats are accepted if they are integers, e.g. 2.0
Exponents: TypeAlias = Coefficients
# a single query point or multiple query points. A number is a query point of a univariate polynomial
QueryPoint: TypeAlias = RealScalar | Coefficients
ComplexQueryPoint: TypeAlias = (
    ComplexScalar
    | SupportsArray
    | Sequence[ComplexScalar | SupportsArray | Sequence[ComplexScalar]]
)
