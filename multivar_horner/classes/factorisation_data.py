"""immutable data classes representing a factorisation

They only store properties and do not contain any logic. All processing is meant to be done by functions which
take these data classes as input and return new ones.

A factorisation is a binary tree ("Horner factorisation tree"). Example: ``c_0 + x_1^2 (c_1 + c_2 x_2 x_3)``

.. code-block:: python

    FactorisedNode(
        factor=ScalarFactor(dimension=0, exponent=2),
        factorised=PolynomialNode(
            monomials=(
                Monomial(coefficient_idx=1, factor=None),
                Monomial(
                    coefficient_idx=2,
                    factor=MonomialFactor(
                        scalar_factors=(ScalarFactor(1, 1), ScalarFactor(2, 1))
                    ),
                ),
            )
        ),
        remainder=PolynomialNode(monomials=(Monomial(coefficient_idx=0, factor=None),)),
    )

NOTE: equal objects have equal hashes. Factors can hence be used as dictionary keys, e.g. for collecting the unique
factors of a factorisation and for assigning addresses to them. The addresses are not a property of the factors,
because they differ between the evaluation methods (C or recipe).
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Union


@dataclass(frozen=True, slots=True)
class ScalarFactor:
    """a factor depending on just one variable: :math:`x_d^e`

    Attributes:
        dimension: the index of the variable, starting with 0
        exponent: the exponent of the variable, at least 1
    """

    dimension: int
    exponent: int


@dataclass(frozen=True, slots=True)
class MonomialFactor:
    """a product of scalar factors: :math:`x_i^j * ... * x_k^l`

    Attributes:
        scalar_factors: at least two scalar factors with different dimensions, in ascending order of the dimension.
            Without a unique order equal products would not be recognised as equal.
    """

    scalar_factors: Tuple[ScalarFactor, ...]


Factor = Union[ScalarFactor, MonomialFactor]


@dataclass(frozen=True, slots=True)
class Factors:
    """all unique factors of a factorisation

    Attributes:
        scalar_factors: includes the scalar factors of all monomial factors
        monomial_factors: the products of multiple scalar factors
    """

    scalar_factors: Tuple[ScalarFactor, ...]
    monomial_factors: Tuple[MonomialFactor, ...]


@dataclass(frozen=True, slots=True)
class Monomial:
    """a coefficient multiplied with a factor: :math:`c_i * f`

    Attributes:
        coefficient_idx: the index of the coefficient in the coefficients of the entire polynomial
        factor: None if the monomial is constant
    """

    coefficient_idx: int
    factor: Optional[Factor]


@dataclass(frozen=True, slots=True)
class PolynomialNode:
    """a polynomial which is not factorised any further (leaf): :math:`c_i * f_i + ... + c_k * f_k`

    Attributes:
        monomials: at least one monomial
    """

    monomials: Tuple[Monomial, ...]


@dataclass(frozen=True, slots=True)
class FactorisedNode:
    """a factorised polynomial: :math:`f * p_1 + p_2`

    Attributes:
        factor: the factor :math:`f`
        factorised: the polynomial :math:`p_1`, the monomials containing the factor after factoring it out
        remainder: the polynomial :math:`p_2`, the remaining monomials. None if all monomials contain the factor
    """

    factor: ScalarFactor
    factorised: "Node"
    remainder: Optional["Node"]


Node = Union[PolynomialNode, FactorisedNode]
