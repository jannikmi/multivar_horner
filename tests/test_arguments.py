import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)

HORNER_CLASSES = [HornerMultivarPolynomial, HornerMultivarPolynomialOpt]
POLY_CLASSES = [MultivarPolynomial, *HORNER_CLASSES]
ARGS = ([1.0, 2.0], [[0, 0], [1, 2]])
FORMATS = {"coeff_fmt_str": "{:.1f}", "factor_fmt_str": "y{dim}**{exp}"}


@pytest.fixture(params=POLY_CLASSES)
def poly_class(request):
    return request.param


@pytest.fixture
def poly(poly_class):
    kwargs = {} if poly_class is MultivarPolynomial else {"keep_tree": True}
    return poly_class(*ARGS, rectify_input=True, **kwargs)


def test_constructor_rejects_unknown_arguments(poly_class):
    for name in ["compute_representatoin", "validate_input"]:
        with pytest.raises(TypeError, match=name):
            poly_class(*ARGS, rectify_input=True, **{name: True})


def test_canonical_form_rejects_horner_options():
    with pytest.raises(TypeError, match="keep_tree"):
        MultivarPolynomial(*ARGS, rectify_input=True, keep_tree=True)


def test_constructor_options_are_keyword_only(poly_class):
    with pytest.raises(TypeError, match="positional"):
        poly_class(*ARGS, True)


def test_methods_reject_unknown_arguments(poly):
    with pytest.raises(TypeError, match="unknown"):
        poly.get_partial_derivative(1, unknown=True)
    with pytest.raises(TypeError, match="unknown"):
        poly.get_gradient(unknown=True)
    with pytest.raises(TypeError, match="unknown"):
        poly.compute_string_representation(unknown=True)
    with pytest.raises(TypeError, match="unknown"):
        poly.change_coefficients(np.ones((2, 1)), in_place=True, unknown=True)
    # the polynomial must not be changed if there is an error
    assert poly.coefficients.flatten().tolist() == [1.0, 2.0]


def test_string_formats(poly_class, poly):
    built = poly_class(
        *ARGS, rectify_input=True, compute_representation=True, **FORMATS
    )
    changed = poly.change_coefficients(
        poly.coefficients, compute_representation=True, **FORMATS
    )
    derivative = poly.get_partial_derivative(2, compute_representation=True, **FORMATS)
    assert "2.0" in str(built) and "y2**2" in str(built)
    assert str(changed) == str(built)
    assert "4.0" in str(derivative) and "y1" in str(derivative)
