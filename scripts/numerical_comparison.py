"""Compare the numerical error with the Horner schemes of SymPy and NumPy.

Reproduce the figure in the documentation (from the root directory of the repository, requires a C compiler)::

    python -m pip install . matplotlib pandas scipy seaborn sympy
    python -m scripts.numerical_comparison
    python -m tests.plotting

The first script stores the results in ``NUMERICAL_COMPARISON_PICKLE``, the second one plots them.
It uses all processor cores. The polynomials, coefficients and query points are the same in every run.

The random polynomials are drawn in the same way as for the other benchmarks.
The ground truth is computed with exact rational arithmetic.
"""

import pickle
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, product

import numpy as np
import sympy

from scripts.speed_comparison import (
    HORNER,
    MAX_NUM_MONOMIALS,
    MIN_NUM_MONOMIALS,
    setup_horner,
)
from tests.helpers import (
    ErrorResult,
    eval_exact,
    numerical_error,
    rnd_input_list,
    rnd_settings_list,
    set_seed,
)
from tests.references import (
    MAX_NUM_MONOMIALS_SYMPY,
    NUMPY_POLYNOMIAL,
    SYMPY_HORNER,
    SYMPY_HORNER_EXACT,
    get_sympy_expression,
    setup_numpy_polynomial,
    setup_sympy,
)
from tests.settings import (
    DEGREE_RANGE,
    DIM_RANGE,
    MAX_INP_MAGNITUDE,
    NR_TEST_POLYNOMIALS,
    NUMERICAL_COMPARISON_PICKLE,
)

NUM_POINTS = 100


def compare(coefficients: np.ndarray, exponents: np.ndarray) -> list[ErrorResult]:
    """:return: the results of all methods which use a Horner scheme"""
    num_monomials, dim = exponents.shape
    coefficients = coefficients.flatten()
    functions = {HORNER: setup_horner(coefficients, exponents)}
    if num_monomials <= MAX_NUM_MONOMIALS_SYMPY:
        for name, digits in ((SYMPY_HORNER, None), (SYMPY_HORNER_EXACT, 17)):
            expression, symbols = get_sympy_expression(coefficients, exponents, digits)
            functions[name] = setup_sympy(expression, symbols, sympy.horner)
    if dim <= 3:
        functions[NUMPY_POLYNOMIAL] = setup_numpy_polynomial(coefficients, exponents)

    points = np.array(rnd_input_list(NUM_POINTS, dim, MAX_INP_MAGNITUDE))
    exact = [eval_exact(x, coefficients, exponents)[0] for x in points]
    results = []
    for name, fct in functions.items():
        errors = [
            float(numerical_error(value, expected) / abs(expected))
            for value, expected in zip(fct(points).tolist(), exact)
        ]
        results.append(ErrorResult(dim, num_monomials, name, float(np.median(errors))))
    return results


def compare_random_polynomials(dim: int, max_degree: int) -> list[ErrorResult]:
    # the results do not depend on the other dimensions and degrees
    set_seed(100 * dim + max_degree)
    results = []
    for args in rnd_settings_list(NR_TEST_POLYNOMIALS, dim, max_degree):
        if MIN_NUM_MONOMIALS <= len(args[0]) <= MAX_NUM_MONOMIALS:
            results += compare(*args)
    print(f"dim: {dim}, max. degree: {max_degree} done", flush=True)
    return results


def main():
    # start with the largest polynomials, which take the longest
    settings = sorted(
        product(DIM_RANGE, DEGREE_RANGE), key=lambda s: (s[1] + 1) ** s[0], reverse=True
    )
    with ProcessPoolExecutor() as executor:
        results = list(
            chain.from_iterable(
                executor.map(compare_random_polynomials, *zip(*settings))
            )
        )
    with open(NUMERICAL_COMPARISON_PICKLE, "wb") as f:
        pickle.dump(results, f)
    print(f"exported the results to {NUMERICAL_COMPARISON_PICKLE}")


if __name__ == "__main__":
    main()
