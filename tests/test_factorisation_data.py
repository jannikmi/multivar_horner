from dataclasses import FrozenInstanceError, fields

import pytest

from multivar_horner.classes.factorisation_data import (
    FactorisedNode,
    Monomial,
    MonomialFactor,
    PolynomialNode,
    ScalarFactor,
)


def construct_tree():
    """c_0 + x_1^2 (c_1 + c_2 x_2 x_3)"""
    product = MonomialFactor((ScalarFactor(1, 1), ScalarFactor(2, 1)))
    return FactorisedNode(
        factor=ScalarFactor(0, 2),
        factorised=PolynomialNode((Monomial(1, None), Monomial(2, product))),
        remainder=PolynomialNode((Monomial(0, None),)),
    )


def test_equality_depends_on_the_content():
    tree = construct_tree()
    assert tree == construct_tree()
    assert hash(tree) == hash(construct_tree())
    assert tree != FactorisedNode(tree.factor, tree.factorised, None)


def test_equal_factors_are_the_same_key():
    factors = [ScalarFactor(0, 1), ScalarFactor(1, 1), ScalarFactor(0, 2)]
    factors += [MonomialFactor(tuple(factors[:2])), MonomialFactor(tuple(factors[1:]))]
    addresses = {factor: idx for idx, factor in enumerate(factors)}
    assert len(addresses) == len(factors)
    assert addresses[ScalarFactor(0, 2)] == 2
    assert addresses[MonomialFactor((ScalarFactor(0, 1), ScalarFactor(1, 1)))] == 3


@pytest.mark.parametrize(
    "instance",
    [
        ScalarFactor(0, 1),
        MonomialFactor((ScalarFactor(0, 1), ScalarFactor(1, 1))),
        Monomial(0, None),
        PolynomialNode((Monomial(0, None),)),
        construct_tree(),
    ],
)
def test_instances_are_immutable(instance):
    for field in fields(instance):
        with pytest.raises(FrozenInstanceError):
            setattr(instance, field.name, None)
