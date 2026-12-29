"""Generate the data of the numerical benchmarks: compare evaluation results with the exact values.

Reproduce the figures in the documentation (from the root directory of the repository)::

    python -m pip install ".[numba]" matplotlib pandas scipy seaborn
    python -m scripts.numerical_stability
    python -m tests.plotting

The first script stores the results in ``TEST_RESULTS_PICKLE``, the second one plots them.
The random polynomials, coefficients and query points are the same in every run.

NOTE: The ranges are set in ``tests/settings.py``. For 6 dimensions and a maximal degree of 6 the first script runs
for one to two minutes. The run time and memory consumption grow quickly with larger ranges:
For 7 dimensions and a maximal degree of 7 there are polynomials with up to 2 million monomials
and the script runs for about 30 minutes.

The ground truth is computed with exact rational arithmetic. It does not require high precision floats.
A small version is part of the test suite: ``tests/test_numerical_stability.py``
"""

import pickle
import random
import tempfile
import time
from itertools import product
from pathlib import Path

import numpy as np

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from multivar_horner.classes import horner_poly
from multivar_horner.global_settings import FLOAT_DTYPE
from tests.helpers import (
    NumericalResult,
    check_numerical_errors,
    numerical_error,
    rnd_settings_list,
)
from tests.settings import (
    DEGREE_RANGE,
    DIM_RANGE,
    MAX_COEFF_MAGNITUDE,
    MAX_INP_MAGNITUDE,
    NR_COEFF_CHANGES,
    NR_TEST_POLYNOMIALS,
    TEST_RESULTS_PICKLE,
)


def evaluate_polynomial(coefficients, exponents) -> list[NumericalResult]:
    results = []
    poly = MultivarPolynomial(coefficients, exponents)
    # find factorisation (expensive)
    # NOTE: compiling C code is not feasible for the largest polynomials.
    # The recipes encode the same operations (the test suite covers both)
    poly_horner = HornerMultivarPolynomial(
        coefficients, exponents, store_numpy_recipe=True
    )
    for _ in range(NR_COEFF_CHANGES):
        # evaluation @ uniformly random point
        x = np.random.uniform(-MAX_INP_MAGNITUDE, MAX_INP_MAGNITUDE, poly.dim)
        # simply change coefficients of the found factorisation (cheap)
        coefficients = np.random.uniform(
            -MAX_COEFF_MAGNITUDE, MAX_COEFF_MAGNITUDE, (poly.num_monomials, 1)
        )
        poly_horner.change_coefficients(coefficients, in_place=True)
        poly.change_coefficients(coefficients, in_place=True)

        p_x = poly.eval(x)
        p_x_horner = poly_horner._eval_recipe(x, dtype=FLOAT_DTYPE)
        expected = check_numerical_errors(
            poly, x, {"canonical": p_x, "horner": p_x_horner}
        )
        results.append(
            NumericalResult(
                dim=poly.dim,
                total_degree=int(poly.total_degree),
                maximal_degree=int(poly.maximal_degree),
                num_monomials=poly.num_monomials,
                num_ops_naive=int(poly.num_ops),
                num_ops_horner=int(poly_horner.num_ops),
                error_naive=float(numerical_error(p_x, expected) / abs(expected)),
                error_horner=float(
                    numerical_error(p_x_horner, expected) / abs(expected)
                ),
            )
        )
    return results


def main():
    results = []
    start = time.time()
    for dim, max_degree in product(DIM_RANGE, DEGREE_RANGE):
        # the results do not depend on the other dimensions and degrees
        seed = 100 * dim + max_degree
        random.seed(seed)
        np.random.seed(seed)
        for coefficients, exponents in rnd_settings_list(
            NR_TEST_POLYNOMIALS, dim, max_degree, max_abs_coeff=MAX_COEFF_MAGNITUDE
        ):
            # do not keep the large recipe files
            with tempfile.TemporaryDirectory() as cache:
                horner_poly.PATH2CACHE = Path(cache)
                results += evaluate_polynomial(coefficients, exponents)
        print(
            f"dim: {dim}, max. degree: {max_degree} done after {time.time() - start:.0f} s",
            flush=True,
        )
        # do not lose the results if a later step fails
        with open(TEST_RESULTS_PICKLE, "wb") as f:
            pickle.dump(results, f)
    print(f"exported numerical test results in {TEST_RESULTS_PICKLE}")


if __name__ == "__main__":
    main()
