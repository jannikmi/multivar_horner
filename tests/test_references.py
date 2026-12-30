"""Compares the evaluation results with those of SymPy and NumPy, like ``scripts/speed_comparison.py``"""

import numpy as np
import pytest

from tests.helpers import rnd_input_list, rnd_settings_list, set_seed
from tests.settings import (
    MAX_COEFF_MAGNITUDE,
    MAX_INP_MAGNITUDE,
    NR_TEST_POLYNOMIALS,
    VALID_TEST_DATA,
)

pytest.importorskip("sympy")
from tests.references import (  # noqa: E402
    NUMPY,
    NUMPY_POLYNOMIAL,
    SYMPY,
    SYMPY_HORNER,
    get_reference_setups,
    get_sympy_expression,
    setup_numpy,
    setup_sympy,
)

NUM_POINTS = 10
# relative to the sum of the absolute values of all monomials: unlike the error relative to the value,
# this also is meaningful if the monomials cancel out
TOLERANCE = 1e-13
# finding the optimal factorisation of larger polynomials takes too long
MAX_NUM_MONOMIALS_OPTIMAL = 9


def check_evaluation(poly, points: np.ndarray, imaginary_parts: np.ndarray) -> None:
    """asserts that all references return the same values, for real and complex points"""
    coefficients, exponents = poly.coefficients.flatten(), poly.exponents
    get_magnitudes = setup_numpy(np.abs(coefficients), exponents)
    setups = get_reference_setups(coefficients, exponents)
    expected_methods = {SYMPY, SYMPY_HORNER, NUMPY}
    if poly.dim <= 3:
        expected_methods.add(NUMPY_POLYNOMIAL)
    assert set(setups) == expected_methods
    references = {name: setup() for name, setup in setups.items()}

    for evaluate, x in (
        (poly.eval, points),
        (poly.eval_complex, points + 1j * imaginary_parts),
    ):
        tolerance = TOLERANCE * get_magnitudes(np.abs(x))
        values = evaluate(x)
        values_single = np.array([evaluate(x_i) for x_i in x])
        assert values.shape == values_single.shape == (len(x),)
        for name, reference in references.items():
            err_msg = f"{name}\n{x=}\n{coefficients=}\n{exponents=}"
            expected = reference(x)
            assert np.all(np.abs(values - expected) <= tolerance), err_msg
            expected = np.array([reference(x_i) for x_i in x])
            assert np.all(np.abs(values_single - expected) <= tolerance), err_msg


def test_sympy_with_exact_coefficients():
    set_seed(0)
    for coefficient in rnd_input_list(1, 100, MAX_COEFF_MAGNITUDE)[0]:
        args = np.array([coefficient]), np.array([[1]])
        evaluate = setup_sympy(*get_sympy_expression(*args, digits=17))
        assert evaluate(np.array([1.0])) == coefficient


def test_valid_test_data(backend):
    _, poly_class = backend
    for (coefficients, exponents, x), _ in VALID_TEST_DATA:
        poly = poly_class(coefficients, exponents, rectify_input=True)
        points = np.array([x])
        check_evaluation(poly, points, imaginary_parts=points[:, ::-1])


@pytest.mark.parametrize(
    "dim, max_degree",
    [(1, 1), (1, 6), (2, 2), (2, 6), (3, 1), (3, 4), (4, 2), (6, 1)],
)
def test_random_polynomials(backend, dim, max_degree):
    mode, poly_class = backend
    set_seed(100 * dim + max_degree)
    all_settings = rnd_settings_list(
        NR_TEST_POLYNOMIALS, dim, max_degree, MAX_COEFF_MAGNITUDE
    )
    if mode == "optimal":
        all_settings = [
            (coefficients, exponents)
            for coefficients, exponents in all_settings
            if len(exponents) <= MAX_NUM_MONOMIALS_OPTIMAL
        ]
        if not all_settings:
            pytest.skip("too large for finding the optimal factorisation")
    for coefficients, exponents in all_settings:
        poly = poly_class(coefficients, exponents)
        if mode in ("c", "recipe"):
            assert poly._use_c_eval == (mode == "c")
        points, imaginary_parts = (
            np.array(rnd_input_list(NUM_POINTS, dim, MAX_INP_MAGNITUDE))
            for _ in range(2)
        )
        check_evaluation(poly, points, imaginary_parts)
