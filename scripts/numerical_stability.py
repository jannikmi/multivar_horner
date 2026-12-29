"""Generate the data of the numerical benchmarks: compare evaluation results with the exact values.

Usage (from the root directory of the repository)::

    python -m scripts.numerical_stability [--max-dim 7] [--max-degree 7]
    python -m tests.plotting

The first command stores the results in ``TEST_RESULTS_PICKLE``, the second one plots them.

NOTE: the run time grows with the (max_degree + 1)^max_dim possible monomials.
The default ranges include polynomials with up to 2 million monomials. Use smaller ranges for a quick check.

The ground truth is computed with exact rational arithmetic. It does not require high precision floats.
A small and deterministic version is part of the test suite: ``tests/test_numerical_stability.py``
"""

import argparse
import pickle
import random
from itertools import product

import numpy as np

from multivar_horner import HornerMultivarPolynomial, MultivarPolynomial
from tests.helpers import (
    eval_exact,
    max_rounding_error,
    numerical_error,
    rnd_settings_list,
)
from tests.settings import (
    MAX_COEFF_MAGNITUDE,
    MAX_DEGREE,
    MAX_DIMENSION,
    MAX_INP_MAGNITUDE,
    NR_COEFF_CHANGES,
    NR_TEST_POLYNOMIALS,
    TEST_RESULTS_PICKLE,
)

SEED = 0


def evaluate_numerical_error(dim, max_degree):
    """
    :return: list of (polynomial, Horner polynomial, exact value, value, value of the Horner polynomial)
    """
    results = []
    max_error = 0.0
    for coefficients, exponents in rnd_settings_list(
        NR_TEST_POLYNOMIALS, dim, max_degree, max_abs_coeff=MAX_COEFF_MAGNITUDE
    ):
        # find factorisation (expensive)
        poly_horner = HornerMultivarPolynomial(coefficients, exponents)
        poly = MultivarPolynomial(coefficients, exponents)

        for _ in range(NR_COEFF_CHANGES):
            # evaluation @ uniformly random point
            x = np.random.uniform(-MAX_INP_MAGNITUDE, MAX_INP_MAGNITUDE, dim)
            # simply change coefficients of the found factorisation (cheap)
            coefficients = np.random.uniform(
                -MAX_COEFF_MAGNITUDE, MAX_COEFF_MAGNITUDE, (len(exponents), 1)
            )
            poly_horner.change_coefficients(coefficients, in_place=True)
            poly.change_coefficients(coefficients, in_place=True)

            p_x_horner = poly_horner.eval(x)
            p_x = poly.eval(x)
            p_x_expected, magnitude = eval_exact(x, coefficients, exponents)
            results.append((poly, poly_horner, p_x_expected, p_x, p_x_horner))

            limit = max_rounding_error(poly, magnitude)
            for value in (p_x, p_x_horner):
                error = numerical_error(value, p_x_expected)
                max_error = max(max_error, float(error))
                if error > limit:
                    raise AssertionError(
                        f"numerical error {float(error):.2e} exceeded the limit of {float(limit):.2e}"
                    )

    print(
        f"dim: {dim}, max. degree: {max_degree}, max. numerical error: {max_error:.2e}"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-dim", type=int, default=MAX_DIMENSION)
    parser.add_argument("--max-degree", type=int, default=MAX_DEGREE)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    results = []
    for dim, max_degree in product(
        range(1, args.max_dim + 1), range(1, args.max_degree + 1)
    ):
        results += evaluate_numerical_error(dim, max_degree)

    print(f"exporting numerical test results in {TEST_RESULTS_PICKLE}")
    with open(TEST_RESULTS_PICKLE, "wb") as f:
        pickle.dump(results, f)


if __name__ == "__main__":
    main()
