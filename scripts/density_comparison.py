"""Compare the evaluation time of dense and sparse polynomials.

Reproduce the figure in the documentation (from the root directory of the repository, requires a C compiler)::

    python -m pip install ".[numba]" matplotlib pandas scipy seaborn sympy
    python -m scripts.density_comparison
    python -m tests.plotting

The first script stores the results in ``DENSITY_COMPARISON_PICKLE``, the second one plots them.
Run the first script on an otherwise idle machine. It takes two to three minutes.

All polynomials have the same number of coefficients. They get sparser with an increasing maximal degree.
The polynomials, coefficients and query points are the same in every run.
"""

import pickle

import numpy as np
import sympy

from scripts.speed_comparison import HORNER, measure_evaluation, setup_horner
from scripts.time_to_first_result import CANONICAL, rnd_polynomial, setup_canonical
from tests.helpers import DensityResult, set_seed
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
from tests.settings import DENSITY_COMPARISON_PICKLE, MAX_INP_MAGNITUDE

DIMENSION = 3
NUM_MONOMIALS = 500
DEGREES = [7, 9, 12, 16, 22, 30, 45]
NUM_POLYNOMIALS = 3  # for every degree
NUM_POINTS = 10_000
NUM_POINTS_CHECKED = 10
NUM_MEASUREMENTS = 3
# in seconds. Do not repeat longer measurements: they are less affected by noise
MAX_DURATION_REPEATED = 0.2


def compare(coefficients, exponents, points) -> dict[str, float]:
    """:return: the evaluation time per point in seconds for every method"""
    expression, symbols = get_sympy_expression(coefficients, exponents, digits=17)
    functions = {
        HORNER: setup_horner(coefficients, exponents),
        CANONICAL: setup_canonical(coefficients, exponents),
        SYMPY_EXACT: setup_sympy(expression, symbols),
        SYMPY_HORNER_EXACT: setup_sympy(expression, symbols, sympy.horner),
        NUMPY: setup_numpy(coefficients, exponents),
        NUMPY_POLYNOMIAL: setup_numpy_polynomial(coefficients, exponents),
    }
    test_points = points[:NUM_POINTS_CHECKED]
    expected = functions[HORNER](test_points)
    atol = 1e-12 * np.abs(coefficients).sum()
    for fct in functions.values():
        np.testing.assert_allclose(fct(test_points), expected, rtol=1e-9, atol=atol)

    durations = measure_evaluation(
        functions, points, NUM_MEASUREMENTS, MAX_DURATION_REPEATED
    )
    return {method: duration / len(points) for method, duration in durations.items()}


def main():
    set_seed(0)
    points = np.random.uniform(
        -MAX_INP_MAGNITUDE, MAX_INP_MAGNITUDE, (NUM_POINTS, DIMENSION)
    )
    results = []
    for degree in DEGREES:
        density = NUM_MONOMIALS / (degree + 1) ** DIMENSION
        for _ in range(NUM_POLYNOMIALS):
            polynomial = rnd_polynomial(DIMENSION, NUM_MONOMIALS, degree)
            results += [
                DensityResult(degree, density, method, duration)
                for method, duration in compare(*polynomial, points).items()
            ]
        print(f"{degree=}, {density=:.1%} done", flush=True)
    with open(DENSITY_COMPARISON_PICKLE, "wb") as f:
        pickle.dump(results, f)
    print(f"exported the results to {DENSITY_COMPARISON_PICKLE}")


if __name__ == "__main__":
    main()
