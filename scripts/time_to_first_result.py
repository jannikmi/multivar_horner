"""Compare the time to the first result: the setup and the first evaluation.

Reproduce the figure in the documentation (from the root directory of the repository, requires a C compiler)::

    python -m pip install ".[numba]" matplotlib pandas scipy seaborn sympy
    python -m scripts.time_to_first_result
    python -m tests.plotting

The first script stores the results in ``TIME_TO_FIRST_RESULT_PICKLE``, the second one plots them.
Run the first script on an otherwise idle machine. It takes about five minutes.

The polynomials, coefficients and query points are the same in every run.
NOTE: The setup of SymPy does not include the time for creating the expression.
"""

import os
import pickle
import tempfile
import time
from functools import partial

import numpy as np
import sympy
from sympy.core.cache import clear_cache

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.cache import CACHE_DIR_ENV
from scripts.speed_comparison import (
    HORNER,
    measure_all,
    measure_evaluation,
    setup_horner,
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
NUMS_MONOMIALS = [5, 10, 20, 50, 100, 200, 500]
NUM_POLYNOMIALS = 3  # for every dimension and number of monomials
NUM_SINGLE_POINTS = 10
NUMS_POINTS = [10**i for i in range(7)]
# in seconds. For slower calls the evaluation of more points is not being measured
MAX_DURATION = 0.02
NUM_MEASUREMENTS = 3


def rnd_polynomial(dim: int, num_monomials: int) -> tuple[np.ndarray, np.ndarray]:
    """:return: a random polynomial of the lowest degree with at most half of all possible monomials"""
    degree = 1
    while (degree + 1) ** dim < 2 * num_monomials:
        degree += 1
    exponents = np.random.permutation(all_possible_exponents(dim, degree))
    return (
        rnd_input_list(1, num_monomials, MAX_COEFF_MAGNITUDE)[0],
        exponents[:num_monomials],
    )


def setup_canonical(coefficients, exponents):
    return MultivarPolynomial(coefficients.reshape(-1, 1), exponents)


def setup_horner_cached(cache, coefficients, exponents):
    """NOTE: has to be called once before measuring, in order to fill the cache"""
    os.environ[CACHE_DIR_ENV] = cache
    poly = HornerMultivarPolynomial(coefficients, exponents)
    poly(np.zeros(poly.dim))  # load the compiled functions
    return poly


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


def compare(coefficients, exponents, points) -> list[TotalTimeResult]:
    """:return: the results of all methods"""
    num_monomials, dim = exponents.shape
    expression, symbols = get_sympy_expression(coefficients, exponents, digits=17)
    setups = {
        HORNER: partial(setup_horner, coefficients, exponents),
        SYMPY_EXACT: partial(setup_sympy, expression, symbols),
        SYMPY_HORNER_EXACT: partial(setup_sympy, expression, symbols, sympy.horner),
        CANONICAL: partial(setup_canonical, coefficients, exponents),
    }
    if dim <= 3:
        setups[NUMPY] = partial(setup_numpy, coefficients, exponents)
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
        setup_cached = partial(setup_horner_cached, cache, coefficients, exponents)
        setup_cached()
        setup_times = measure_all(
            {**setups, HORNER_CACHED: setup_cached}, measure_setup, NUM_MEASUREMENTS
        )

    # the results do not depend on whether the setup has been cached
    del functions[HORNER_CACHED]
    single_point = measure_single_point(functions, points)
    many_points = measure_many_points(functions, points)
    single_point[HORNER_CACHED] = single_point[HORNER]
    many_points[HORNER_CACHED] = many_points[HORNER]
    return [
        TotalTimeResult(dim, num_monomials, m, setup, single_point[m], many_points[m])
        for m, setup in setup_times.items()
    ]


def main():
    set_seed(0)
    # exclude costs which only occur once, e.g. of the first import
    compare(np.ones(2), all_possible_exponents(1, 1), np.zeros((NUM_SINGLE_POINTS, 1)))

    results = []
    for dim in DIMENSIONS:
        points = np.random.uniform(
            -MAX_INP_MAGNITUDE, MAX_INP_MAGNITUDE, (max(NUMS_POINTS), dim)
        )
        for num_monomials in NUMS_MONOMIALS:
            for _ in range(NUM_POLYNOMIALS):
                results += compare(*rnd_polynomial(dim, num_monomials), points)
            print(f"dim: {dim}, coefficients: {num_monomials} done", flush=True)
    with open(TIME_TO_FIRST_RESULT_PICKLE, "wb") as f:
        pickle.dump(results, f)
    print(f"exported the results to {TIME_TO_FIRST_RESULT_PICKLE}")


if __name__ == "__main__":
    main()
