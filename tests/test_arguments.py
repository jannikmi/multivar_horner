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


def test_method_options_are_keyword_only(poly):
    calls = [
        lambda: poly.eval([1.0, 2.0], True),
        lambda: poly([1.0, 2.0], True),
        lambda: poly.eval_complex([1.0, 2.0], True),
        lambda: poly.change_coefficients([1.0, 2.0], True),
        lambda: poly.compute_string_representation("{:.1f}"),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="positional"):
            call()


@pytest.mark.parametrize("rectify_input", [True, False])
def test_input_arrays_are_copied(poly_class, rectify_input):
    coefficients = np.array([[1.0], [2.0]])
    exponents = np.array([[0, 0], [1, 2]], dtype=np.uint32)
    x = np.array([2.0, 3.0])
    poly = poly_class(coefficients, exponents, rectify_input=rectify_input)
    coefficients[:] = 5.0
    exponents[:] = 7
    assert poly(x) == 37.0
    assert poly.exponents.tolist() == [[0, 0], [1, 2]]

    for in_place in (False, True):
        coefficients[:] = 1.0
        changed = poly.change_coefficients(
            coefficients, rectify_input=rectify_input, in_place=in_place
        )
        coefficients[:] = 5.0
        assert changed(x) == 19.0


def test_default_string_representation(poly_class, poly):
    expected = f"[#ops={poly.num_ops}] p(x)"
    assert str(poly) == repr(poly) == expected
    # also if cached instructions are being reused
    assert str(poly_class(*ARGS, rectify_input=True)) == expected
    assert str(poly.change_coefficients(poly.coefficients)) == expected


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


def test_representation_of_large_exponents():
    poly = HornerMultivarPolynomial(
        [1.0, 2.0], [[12], [1]], compute_representation=True
    )
    assert str(poly).endswith("p(x) = x_1 (x_1^11 (1.0) + 2.0)")


def test_change_coefficients_of_deeply_nested_factorisation():
    exponents = np.arange(1, 501).reshape(-1, 1)
    poly = HornerMultivarPolynomial(np.ones(500), exponents, keep_tree=True)
    changed = poly.change_coefficients(np.full(500, 2.0))
    assert changed.factorisation_tree is poly.factorisation_tree
    assert changed.exponents is not poly.exponents
    assert (poly([1.0]), changed([1.0])) == (500.0, 1000.0)
