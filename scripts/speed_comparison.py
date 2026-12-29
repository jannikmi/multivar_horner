"""Compare the evaluation speed with alternatives based on SymPy and NumPy.

Reproduce the tables in the documentation (from the root directory of the repository, requires a C compiler)::

    python -m pip install . sympy
    python -m scripts.speed_comparison

The second command overwrites ``docs/speed_comparison.inc``. Run it on an otherwise idle machine.
It takes about a minute.

The polynomials consist of all or of randomly chosen monomials up to a total degree.
The monomials, coefficients and query points are the same in every run. All methods must return the same values.

NOTE: The setup of SymPy does not include the time for creating the expression.
"""

import os
import platform
import re
import tempfile
import time
import timeit
from functools import partial
from importlib.metadata import version
from itertools import product
from math import ceil, inf
from pathlib import Path

import numpy as np
import sympy

from multivar_horner import HornerMultivarPolynomial
from multivar_horner.cache import CACHE_DIR_ENV

OUTPUT_FILE = Path(__file__).parent.parent / "docs" / "speed_comparison.inc"

# (dimensions, total degree, amount of randomly chosen monomials or None for all monomials)
POLYNOMIALS = [
    (1, 5, None),
    (2, 3, None),
    (3, 5, None),
    (5, 4, None),
    (6, 6, None),
    (5, 8, 50),
    (6, 8, 200),
]
NUM_POINTS = 10_000
MIN_DURATION = 0.02  # in seconds, per measurement
NUM_MEASUREMENTS = 15

HORNER = "multivar_horner"
SYMPY = "SymPy lambdify"
SYMPY_HORNER = "SymPy horner + lambdify"
NUMPY = "NumPy"
NUMPY_POLYNOMIAL = "numpy.polynomial"
METHODS = [HORNER, SYMPY, SYMPY_HORNER, NUMPY, NUMPY_POLYNOMIAL]


def all_exponents(dim: int, degree: int) -> np.ndarray:
    exponents = [e for e in product(range(degree + 1), repeat=dim) if sum(e) <= degree]
    return np.array(exponents, dtype=np.uint32)


def setup_horner(coefficients, exponents):
    # do not reuse cached instructions: include the factorisation and the compilation
    with tempfile.TemporaryDirectory() as cache:
        os.environ[CACHE_DIR_ENV] = cache
        poly = HornerMultivarPolynomial(coefficients, exponents)
        assert poly.use_c_eval, "a C compiler is required"
        poly(np.zeros(poly.dim))  # load the compiled functions
    return poly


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
        monomials = np.ones((len(x), len(exponents)))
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


def get_call_count(fct, x) -> int:
    """:return: the amount of calls required for a measurement of sufficient duration"""
    number = 1
    while (duration := timeit.timeit(partial(fct, x), number=number)) < MIN_DURATION:
        number = max(2 * number, ceil(number * MIN_DURATION / max(duration, 1e-9)))
    return number


def compare(
    dim: int, degree: int, num_monomials: int | None
) -> tuple[int, dict[str, list[float]]]:
    """:return: amount of monomials and for each method the durations of: setup, single point, many points"""
    rng = np.random.default_rng(100 * dim + degree)
    exponents = all_exponents(dim, degree)
    if num_monomials is not None:
        exponents = rng.choice(exponents, num_monomials, replace=False)
    coefficients = rng.uniform(-1, 1, len(exponents))
    points = rng.uniform(-1, 1, (NUM_POINTS, dim))

    symbols = sympy.symbols(f"x:{dim}")
    terms = {tuple(map(int, e)): float(c) for e, c in zip(exponents, coefficients)}
    expression = sympy.Poly.from_dict(terms, *symbols).as_expr()

    setups = {
        HORNER: lambda: setup_horner(coefficients, exponents),
        SYMPY: lambda: setup_sympy(expression, symbols),
        SYMPY_HORNER: lambda: setup_sympy(expression, symbols, sympy.horner),
        NUMPY: lambda: setup_numpy(coefficients, exponents),
    }
    if dim <= 3:
        setups[NUMPY_POLYNOMIAL] = lambda: setup_numpy_polynomial(
            coefficients, exponents
        )

    results = {}
    measurements = []
    expected = None
    for name, setup in setups.items():
        start = time.perf_counter()
        fct = setup()
        results[name] = [time.perf_counter() - start, inf, inf]
        values = fct(points)
        expected = values if expected is None else expected
        np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(fct(points[0]), expected[0], rtol=1e-9, atol=1e-12)
        for idx, x in ((1, points[0]), (2, points)):
            measurements.append((name, idx, fct, x, get_call_count(fct, x)))

    # NOTE: alternate between the methods. Otherwise a temporarily slower machine only affects some of them
    for _ in range(NUM_MEASUREMENTS):
        for name, idx, fct, x, number in measurements:
            duration = timeit.timeit(partial(fct, x), number=number) / number
            results[name][idx] = min(results[name][idx], duration)
    return len(exponents), results


def table(title: str, rows: list[list[str]]) -> str:
    lines = [f".. list-table:: {title}", "   :header-rows: 1", ""]
    for row in rows:
        for i, cell in enumerate(row):
            lines.append(f"   {'* -' if i == 0 else '  -'} {cell}".rstrip())
    return "\n".join(lines) + "\n"


def format_number(value: float) -> str:
    """rounds to two significant digits, the measurements are not more accurate"""
    return f"{float(f'{value:.1e}'):,.10g}"


def break_even(horner, other, idx: int) -> str:
    """:return: the amount of evaluations after which the setup of the Horner factorisation has paid off"""
    if other[idx] <= horner[idx]:
        return "never"
    return format_number(
        max(1, ceil((horner[0] - other[0]) / (other[idx] - horner[idx])))
    )


def get_cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return re.search(r"model name\s*:\s*(.*)", f.read()).group(1)
    except (OSError, AttributeError):
        return platform.processor() or platform.machine()


def main():
    compare(1, 1, None)  # exclude costs which only occur once, e.g. of the first import
    all_results = []
    for args in POLYNOMIALS:
        num_monomials, results = compare(*args)
        all_results.append(([*map(str, args[:2]), str(num_monomials)], results))
        print(f"{args} done", flush=True)

    properties = ["variables", "degree", "monomials"]
    sections = [
        f"Measured with ``multivar_horner {version('multivar_horner')}``, ``python {platform.python_version()}``, "
        f"``numpy {np.__version__}`` and ``sympy {sympy.__version__}``\n"
        f"on {get_cpu_name()} ({platform.system()}).\n"
    ]
    for title, idx, factor in (
        ("evaluation of a single point in µs", 1, 1e6),
        (f"evaluation of {NUM_POINTS:,} points in ms", 2, 1e3),
        ("setup time in ms", 0, 1e3),
    ):
        rows = [
            props
            + [format_number(r[m][idx] * factor) if m in r else "" for m in METHODS]
            for props, r in all_results
        ]
        sections.append(table(title, [properties + METHODS, *rows]))

    for title, idx in (
        ("amount of single point evaluations until the setup has paid off", 1),
        (
            f"amount of evaluations of {NUM_POINTS:,} points until the setup has paid off",
            2,
        ),
    ):
        rows = [
            props
            + [break_even(r[HORNER], r[m], idx) if m in r else "" for m in METHODS[1:]]
            for props, r in all_results
        ]
        sections.append(table(title, [properties + METHODS[1:], *rows]))

    OUTPUT_FILE.write_text("\n\n".join(sections), encoding="utf-8")
    print(f"exported the results to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
