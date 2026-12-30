"""Compare the time to the first result: the setup and the first evaluation.

Reproduce the figure in the documentation (from the root directory of the repository, requires a C compiler)::

    python -m pip install ".[numba]" matplotlib pandas scipy seaborn sympy
    python -m scripts.time_to_first_result
    python -m tests.plotting

The first script stores the results in ``TIME_TO_FIRST_RESULT_PICKLE``, the second one plots them.
Run the first script on an otherwise idle machine. It takes about ten minutes.

The polynomials, coefficients and query points are the same in every run.
NOTE: The setup of SymPy does not include the time for creating the expression.
NOTE: The classes of this package validate their input, the other methods do not.
For a fair comparison the validation is being skipped, cf. ``skip_validation()``.
"""

import os
import pickle
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from unittest import mock

import numpy as np
import sympy
from sympy.core.cache import clear_cache

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes import abstract_poly, horner_poly, regular_poly
from multivar_horner.constants import FLOAT_DTYPE, UINT_DTYPE
from scripts.speed_comparison import (
    HORNER,
    measure_all,
    measure_evaluation,
)
from tests.helpers import (
    TotalTimeResult,
    all_possible_exponents,
    rnd_input_list,
    set_seed,
)
from tests.references import (
    NUMPY,
    NUMPY_POLYNOMIAL,
    SYMPY_EXACT,
    SYMPY_HORNER_EXACT,
    get_sympy_expression,
    setup_numpy,
    setup_numpy_polynomial,
    setup_sympy,
)
from tests.settings import (
    MAX_COEFF_MAGNITUDE,
    MAX_INP_MAGNITUDE,
    TIME_TO_FIRST_RESULT_PICKLE,
)

HORNER_CACHED = "multivar_horner (cached)"
CANONICAL = "MultivarPolynomial"
DIMENSIONS = [3, 5]
SPARSE_DIMENSION, SPARSE_DEGREE = 3, 10
NUMS_MONOMIALS = [5, 10, 20, 50, 100, 200, 500]
NUM_POLYNOMIALS = 3  # for every kind and size of polynomials
NUM_SINGLE_POINTS = 10
NUMS_POINTS = [10**i for i in range(7)]
# in seconds. For slower calls the evaluation of more points is not being measured
MAX_DURATION = 0.05
NUM_MEASUREMENTS = 3


def get_dense_degree(dim: int, num_monomials: int) -> int:
    """:return: the lowest maximal degree with at least twice as many possible monomials"""
    degree = 1
    while (degree + 1) ** dim < 2 * num_monomials:
        degree += 1
    return degree


def rnd_polynomial(
    dim: int, num_monomials: int, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """:return: the coefficients and exponents. No variable has an exponent larger than ``degree``"""
    exponents = np.random.permutation(all_possible_exponents(dim, degree))
    return (
        rnd_input_list(1, num_monomials, MAX_COEFF_MAGNITUDE)[0],
        exponents[:num_monomials],
    )


@contextmanager
def skip_validation():
    """the classes of this package neither validate the polynomials nor the query points

    IMPORTANT: only for measuring. The input must be valid and already have the required data types and shapes
    """
    with (
        mock.patch.object(
            abstract_poly, "validate_construction_parameters", lambda c, e: (c, e)
        ),
        mock.patch.object(horner_poly, "validate_query_point", lambda x, dim: x),
        mock.patch.object(regular_poly, "validate_query_point", lambda x, dim: x),
    ):
        yield


def setup_canonical(coefficients, exponents):
    poly = MultivarPolynomial(coefficients, exponents, rectify_input=False)
    return partial(poly.eval, rectify_input=False)


def setup_horner_cached(cache, coefficients, exponents):
    """NOTE: has to be called once before measuring, in order to fill the cache"""
    os.environ[CACHE_DIR_ENV] = cache
    poly = HornerMultivarPolynomial(coefficients, exponents, rectify_input=False)
    evaluate = partial(poly.eval, rectify_input=False)
    evaluate(np.zeros(poly.dim))  # load the compiled functions
    assert poly._use_c_eval, "a C compiler is required"
    return evaluate


def setup_horner(coefficients, exponents):
    # an empty cache: the setup includes the factorisation and the compilation
    with tempfile.TemporaryDirectory() as cache:
        return setup_horner_cached(cache, coefficients, exponents)


def measure_single_point(functions: dict, points) -> dict[str, float]:
    """:return: the average duration of evaluating different points one by one

    NOTE: a single point is not representative. E.g. NumPy computes the powers of positive numbers much faster
    """

    def evaluate_separately(fct, x):
        for x_i in x:
            fct(x_i)

    functions = {n: partial(evaluate_separately, f) for n, f in functions.items()}
    durations = measure_evaluation(
        functions, points[:NUM_SINGLE_POINTS], NUM_MEASUREMENTS
    )
    return {name: d / NUM_SINGLE_POINTS for name, d in durations.items()}


def measure_many_points(functions: dict, points) -> dict[str, dict[int, float]]:
    """:return: the durations by the number of points, up to ``MAX_DURATION`` for every function"""
    durations: dict[str, dict[int, float]] = {name: {} for name in functions}
    for num_points in NUMS_POINTS:
        measured = measure_evaluation(functions, points[:num_points], NUM_MEASUREMENTS)
        for name, duration in measured.items():
            durations[name][num_points] = duration
        functions = {n: f for n, f in functions.items() if measured[n] <= MAX_DURATION}
    return durations


def compare(coefficients, exponents, points, sparse=False) -> list[TotalTimeResult]:
    """:return: the results of all methods"""
    num_monomials, dim = exponents.shape
    expression, symbols = get_sympy_expression(coefficients, exponents, digits=17)
    # the input required by the classes of this package
    arrays = coefficients.astype(FLOAT_DTYPE)[:, None], exponents.astype(UINT_DTYPE)
    setups = {
        HORNER: partial(setup_horner, *arrays),
        SYMPY_EXACT: partial(setup_sympy, expression, symbols),
        SYMPY_HORNER_EXACT: partial(setup_sympy, expression, symbols, sympy.horner),
        CANONICAL: partial(setup_canonical, *arrays),
        NUMPY: partial(setup_numpy, coefficients, exponents),
    }
    if dim <= 3:
        setups[NUMPY_POLYNOMIAL] = partial(
            setup_numpy_polynomial, coefficients, exponents
        )
    functions = {}

    def measure_setup(name, setup) -> float:
        clear_cache()  # SymPy would reuse the results of the previous setup
        start = time.perf_counter()
        functions[name] = setup()
        return time.perf_counter() - start

    with tempfile.TemporaryDirectory() as cache:
        setup_cached = partial(setup_horner_cached, cache, *arrays)
        setup_cached()
        setup_times = measure_all(
            {**setups, HORNER_CACHED: setup_cached}, measure_setup, NUM_MEASUREMENTS
        )

    # the results do not depend on whether the setup has been cached
    del functions[HORNER_CACHED]

    test_points = points[:NUM_SINGLE_POINTS]
    expected = functions[HORNER](test_points)
    tolerance = {"rtol": 1e-9, "atol": 1e-12 * np.abs(coefficients).sum()}
    for fct in functions.values():
        np.testing.assert_allclose(fct(test_points), expected, **tolerance)
        np.testing.assert_allclose(fct(test_points[0]), expected[0], **tolerance)

    single_point = measure_single_point(functions, points)
    many_points = measure_many_points(functions, points)
    single_point[HORNER_CACHED] = single_point[HORNER]
    many_points[HORNER_CACHED] = many_points[HORNER]
    return [
        TotalTimeResult(
            dim, sparse, num_monomials, m, setup, single_point[m], many_points[m]
        )
        for m, setup in setup_times.items()
    ]


def main():
    set_seed(0)
    # exclude costs which only occur once, e.g. of the first import
    compare(np.ones(2), all_possible_exponents(1, 1), np.zeros((NUM_SINGLE_POINTS, 1)))

    results = []
    kinds = [(dim, False) for dim in DIMENSIONS] + [(SPARSE_DIMENSION, True)]
    for dim, sparse in kinds:
        points = np.random.uniform(
            -MAX_INP_MAGNITUDE, MAX_INP_MAGNITUDE, (max(NUMS_POINTS), dim)
        )
        for num_monomials in NUMS_MONOMIALS:
            degree = SPARSE_DEGREE if sparse else get_dense_degree(dim, num_monomials)
            for _ in range(NUM_POLYNOMIALS):
                polynomial = rnd_polynomial(dim, num_monomials, degree)
                results += compare(*polynomial, points, sparse)
            print(f"{dim=}, {sparse=}, {num_monomials=} done", flush=True)
    with open(TIME_TO_FIRST_RESULT_PICKLE, "wb") as f:
        pickle.dump(results, f)
    print(f"exported the results to {TIME_TO_FIRST_RESULT_PICKLE}")


if __name__ == "__main__":
    with skip_validation():
        main()
