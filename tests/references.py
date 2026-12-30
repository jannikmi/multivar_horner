"""Alternatives for evaluating polynomials, based on SymPy and NumPy.

Used for testing the evaluation results and for comparing the speed, cf. ``scripts/speed_comparison.py``.
"""

from functools import partial
from typing import Callable

import numpy as np
import sympy

# leave out SymPy for larger polynomials: the setup with sympy.horner() would take up to a minute
MAX_NUM_MONOMIALS_SYMPY = 1000

SYMPY = "SymPy lambdify"
SYMPY_HORNER = "SymPy horner + lambdify"
NUMPY = "NumPy"
NUMPY_POLYNOMIAL = "numpy.polynomial"


def setup_sympy(expression, symbols, transform=None):
    if transform is not None:
        expression = transform(expression, wrt=symbols)
    fct = sympy.lambdify(symbols, expression, modules="numpy", cse=True)

    def evaluate(x):
        # NOTE: python floats are much faster than numpy scalars
        return fct(*(x.tolist() if x.ndim == 1 else x.T))

    return evaluate


def setup_numpy(coefficients, exponents):
    """a vectorised evaluation which computes every power of a variable only once"""
    exponents = exponents.astype(np.intp)
    degrees = np.arange(exponents.max() + 1)

    def evaluate(x):
        if x.ndim == 1:
            return np.prod(x**exponents, axis=1) @ coefficients
        monomials = np.ones((len(x), len(exponents)), dtype=x.dtype)
        for x_i, exponents_i in zip(x.T, exponents.T):
            monomials *= (x_i[:, None] ** degrees)[:, exponents_i]
        return monomials @ coefficients

    return evaluate


def setup_numpy_polynomial(coefficients, exponents):
    dim = exponents.shape[1]
    grid = np.zeros(exponents.max(axis=0) + 1)
    grid[tuple(exponents.T)] = coefficients
    module = np.polynomial.polynomial
    fct = {1: module.polyval, 2: module.polyval2d, 3: module.polyval3d}[dim]
    return lambda x: fct(*x.T, grid)


def get_reference_setups(
    coefficients: np.ndarray, exponents: np.ndarray
) -> dict[str, Callable]:
    """
    :param coefficients: of a single polynomial, one dimensional
    :return: the setup of every method applicable to this polynomial. The setups return the evaluation functions,
        which accept a single or multiple query points
    """
    dim = exponents.shape[1]
    setups = {}
    if len(exponents) <= MAX_NUM_MONOMIALS_SYMPY:
        symbols = sympy.symbols(f"x:{dim}")
        terms = {tuple(map(int, e)): float(c) for e, c in zip(exponents, coefficients)}
        expression = sympy.Poly.from_dict(terms, *symbols).as_expr()
        setups[SYMPY] = partial(setup_sympy, expression, symbols)
        setups[SYMPY_HORNER] = partial(setup_sympy, expression, symbols, sympy.horner)
    setups[NUMPY] = partial(setup_numpy, coefficients, exponents)
    if dim <= 3:
        setups[NUMPY_POLYNOMIAL] = partial(
            setup_numpy_polynomial, coefficients, exponents
        )
    return setups
