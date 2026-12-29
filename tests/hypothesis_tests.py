from typing import Tuple

import hypothesis as h
import numpy as np
import numpy.testing
from hypothesis import strategies as s

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.global_settings import COMPLEX_DTYPE, FLOAT_DTYPE
from multivar_horner.helper_fcts import (
    rectify_construction_parameters,
    rectify_query_point,
)
from tests.helpers import all_possible_exponents

REQUIRED_REL_PRECISION = 1e-4
REQUIRED_ABS_PRECISION = 5

# Keep these correctness checks finite and reasonably conditioned.
# Extreme-range numerical stability is tracked separately in issue #36.
FLOAT_MAX_VAL = 10.0
FLOAT_MIN_VAL = 1e-3
MAX_DIM = 3
MAX_DEG = 3

dimensions = s.integers(min_value=1, max_value=MAX_DIM)
poly_degrees = s.integers(min_value=0, max_value=MAX_DEG)
unsigned_float_sampling = s.floats(
    min_value=FLOAT_MIN_VAL,
    max_value=FLOAT_MAX_VAL,
    allow_infinity=False,
    allow_nan=False,
)


@s.composite
def float_sampling(draw) -> float:
    val = draw(unsigned_float_sampling)
    sign = draw(s.booleans())
    if sign:
        val = -val
    return val


@s.composite
def query_point_sampling_complex(draw) -> complex:
    real_part = draw(float_sampling())
    imaginary_part = draw(float_sampling())
    query_point = complex(real_part, imaginary_part)
    return query_point


@s.composite
def poly_param_sampling(draw) -> Tuple[np.ndarray, np.ndarray]:
    # NOTE: obtain internal events via conversion of incoming events (more realistic)
    # rather than sampling internal event types directly
    dimension = draw(dimensions)
    poly_degree = draw(poly_degrees)
    possible_exponents = all_possible_exponents(dimension, poly_degree)
    np.random.shuffle(possible_exponents)
    nr_monomials_max = len(possible_exponents)
    # there must be at least 1 entry ('active' monomial)
    nr_monomials = draw(s.integers(min_value=1, max_value=nr_monomials_max))
    exponent_matrix = possible_exponents[:nr_monomials]

    coefficients = draw(
        s.lists(float_sampling(), min_size=nr_monomials, max_size=nr_monomials)
    )

    coefficients, exponent_matrix = rectify_construction_parameters(
        coefficients, exponent_matrix
    )
    return coefficients, exponent_matrix


@s.composite
def poly_sampling(draw) -> Tuple[MultivarPolynomial, HornerMultivarPolynomial]:
    coefficients, exponents = draw(poly_param_sampling())
    poly = MultivarPolynomial(
        coefficients,
        exponents,
        rectify_input=False,
        compute_representation=True,
        verbose=False,
    )
    poly_h = HornerMultivarPolynomial(
        coefficients,
        exponents,
        rectify_input=False,
        compute_representation=True,
        verbose=False,
    )
    return poly, poly_h


@s.composite
def example_case_sampling(
    draw,
) -> Tuple[MultivarPolynomial, HornerMultivarPolynomial, np.ndarray]:
    poly, poly_h = draw(poly_sampling())
    nr_dims = poly.dim
    x = draw(s.lists(float_sampling(), min_size=nr_dims, max_size=nr_dims))
    x = rectify_query_point(x)
    return poly, poly_h, x


@s.composite
def example_case_sampling_complex(
    draw,
) -> Tuple[MultivarPolynomial, HornerMultivarPolynomial, np.ndarray]:
    poly, poly_h = draw(poly_sampling())
    nr_dims = poly.dim
    x = draw(
        s.lists(query_point_sampling_complex(), min_size=nr_dims, max_size=nr_dims)
    )
    x = rectify_query_point(x, dtype=COMPLEX_DTYPE)
    return poly, poly_h, x


@h.settings(
    deadline=None,  # varying execution times
)
@h.given(params=example_case_sampling())
def test_c_eval(params):
    poly, poly_h, x = params

    res = poly(x)
    res_h = poly_h._eval_c(x)
    coefficients = poly.coefficients
    exponents = poly.exponents
    all_close(res, res_h, coefficients, exponents, x)


@h.settings(
    deadline=None,  # varying execution times
)
@h.given(params=example_case_sampling())
def test_recipe_eval(params):
    poly, poly_h, x = params

    res = poly(x)
    res_h = poly_h._eval_recipe(x, dtype=FLOAT_DTYPE)
    coefficients = poly.coefficients
    exponents = poly.exponents
    all_close(res, res_h, coefficients, exponents, x)


@h.settings(
    deadline=None,  # varying execution times
)
@h.given(params=example_case_sampling_complex())
def test_complex_eval(params):
    poly, poly_h, x = params

    res = poly.eval_complex(x)
    res_h = poly_h.eval_complex(x)
    coefficients = poly.coefficients
    exponents = poly.exponents
    all_close(res, res_h, coefficients, exponents, x)


@h.settings(
    deadline=None,  # varying execution times
)
@h.given(
    params=poly_param_sampling(),
    num_polynomials=s.integers(min_value=2, max_value=5),
    num_points=s.integers(min_value=1, max_value=5),
    seed=s.integers(min_value=0, max_value=2**32 - 1),
)
def test_multiple_polynomials(params, num_polynomials, num_points, seed):
    """evaluating polynomials with the same exponents together or separately must be equivalent"""
    _, exponents = params
    num_monomials, dim = exponents.shape
    rng = np.random.default_rng(seed)
    coefficients = rng.uniform(-10, 10, size=(num_monomials, num_polynomials))
    x = rng.uniform(-3, 3, size=(num_points, dim))
    x_complex = x + 1j * rng.uniform(-3, 3, size=x.shape)

    poly = MultivarPolynomial(coefficients, exponents)
    poly_h = HornerMultivarPolynomial(coefficients, exponents)
    columns = [coefficients[:, [j]] for j in range(num_polynomials)]
    singles = [poly.change_coefficients(c) for c in columns]
    singles_h = [poly_h.change_coefficients(c) for c in columns]

    def eval_recipe(p, points):
        return p._eval_recipe(points, dtype=points.dtype.type)

    for evaluate, together, separate, points in (
        (MultivarPolynomial.eval, poly, singles, x),
        (MultivarPolynomial.eval_complex, poly, singles, x_complex),
        (HornerMultivarPolynomial._eval_c, poly_h, singles_h, x),
        (eval_recipe, poly_h, singles_h, x),
        (eval_recipe, poly_h, singles_h, x_complex),
    ):
        err_msg = f"{evaluate=}\n{points=}\n{coefficients=}\n{exponents=}"
        # the rounding errors scale with the size of the summands, not with their (possibly tiny) sum
        monomials = np.prod(np.abs(points)[:, None, :] ** exponents, axis=-1)
        tolerance = 1e-12 * (monomials @ np.abs(coefficients))

        values = evaluate(together, points)
        assert values.shape == (num_points, num_polynomials)
        expected = np.stack([evaluate(p, points) for p in separate], axis=-1)
        assert np.all(np.abs(values - expected) <= tolerance), err_msg
        # both representations must agree
        reference = poly.eval if points is x else poly.eval_complex
        assert np.all(np.abs(values - reference(points)) <= tolerance), err_msg

        value = evaluate(together, points[0])
        assert value.shape == (num_polynomials,)
        assert np.all(np.abs(value - expected[0]) <= tolerance[0]), err_msg


def all_close(res1, res2, coefficients, exponents, x):
    err_msg = f"{x=}\n{coefficients=}\n{exponents=}"
    if abs(res1) < 1e-5:
        np.testing.assert_almost_equal(
            res1, res2, decimal=REQUIRED_ABS_PRECISION, err_msg=err_msg
        )
    else:
        np.testing.assert_allclose(
            res1, res2, rtol=REQUIRED_REL_PRECISION, err_msg=err_msg
        )
