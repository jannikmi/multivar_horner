"""Compare the evaluation speed with alternatives based on SymPy and NumPy.

Reproduce the figures and tables in the documentation (from the root directory of the repository,
requires a C compiler)::

    python -m pip install . matplotlib pandas scipy seaborn sympy
    python -m scripts.speed_comparison
    python -m tests.plotting

The first script overwrites ``docs/speed_comparison.inc`` and stores the results of the sweep in
``SPEED_COMPARISON_PICKLE``. The second one plots them. Run the first script on an otherwise idle machine. It takes about five minutes.

The sweep uses random polynomials, drawn in the same way as for the numerical benchmarks. The polynomials,
coefficients and query points are the same in every run. All methods must return the same values.

NOTE: The setup of SymPy does not include the time for creating the expression.
"""

import os
import pickle
import platform
import random
import re
import subprocess
import tempfile
import time
import timeit
from functools import partial
from itertools import product
from math import ceil, inf
from pathlib import Path

import numpy as np
import sympy
from sympy.core.cache import clear_cache

from multivar_horner import HornerMultivarPolynomial
from multivar_horner.cache import CACHE_DIR_ENV
from tests.helpers import (
    SpeedResult,
    all_possible_exponents,
    rnd_input_list,
    rnd_settings_list,
)
from tests.plotting import compute_lucrativity
from tests.settings import (
    DEGREE_RANGE,
    DIM_RANGE,
    MAX_COEFF_MAGNITUDE,
    MAX_INP_MAGNITUDE,
    NR_POLYNOMIALS_SPEED_COMPARISON,
    SPEED_COMPARISON_PICKLE,
)

ROOT_DIR = Path(__file__).parent.parent
OUTPUT_FILE = ROOT_DIR / "docs" / "speed_comparison.inc"
COMMIT_URL = "https://github.com/jannikmi/multivar_horner/commit/"

# polynomials shown in the tables: (dimensions, total degree), consisting of all possible monomials
TABLE_POLYNOMIALS = [(3, 5), (6, 6)]
# of the polynomials in the sweep
MIN_NUM_MONOMIALS, MAX_NUM_MONOMIALS = 2, 5000
# leave out SymPy for larger polynomials: the setup with sympy.horner() would take up to a minute
MAX_NUM_MONOMIALS_SYMPY = 1000
NUM_POINTS = 10_000
MIN_DURATION = 0.01  # in seconds, per measurement
NUM_MEASUREMENTS = 5

HORNER = "multivar_horner"
SYMPY = "SymPy lambdify"
SYMPY_HORNER = "SymPy horner + lambdify"
NUMPY = "NumPy"
NUMPY_POLYNOMIAL = "numpy.polynomial"
METHODS = [HORNER, SYMPY, SYMPY_HORNER, NUMPY, NUMPY_POLYNOMIAL]


def setup_horner(coefficients, exponents):
    # do not reuse cached instructions: include the factorisation and the compilation
    with tempfile.TemporaryDirectory() as cache:
        os.environ[CACHE_DIR_ENV] = cache
        poly = HornerMultivarPolynomial(coefficients, exponents)
        poly(np.zeros(poly.dim))  # load the compiled functions
        assert poly._use_c_eval, "a C compiler is required"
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


def measure_all(functions: dict, measure) -> dict[str, float]:
    """:return: the fastest of several measurements for every function

    NOTE: alternates between the functions. Otherwise a temporarily slower machine only affects some of them
    """
    fastest = dict.fromkeys(functions, inf)
    for _ in range(NUM_MEASUREMENTS):
        for name, fct in functions.items():
            fastest[name] = min(fastest[name], measure(name, fct))
    return fastest


def measure_evaluation(functions: dict, x: np.ndarray) -> dict[str, float]:
    numbers = {name: get_call_count(fct, x) for name, fct in functions.items()}

    def measure(name, fct) -> float:
        return timeit.timeit(partial(fct, x), number=numbers[name]) / numbers[name]

    return measure_all(functions, measure)


def compare(coefficients: np.ndarray, exponents: np.ndarray) -> list[SpeedResult]:
    """:return: the results of all methods"""
    dim = exponents.shape[1]
    coefficients = coefficients.flatten()
    points = np.array(rnd_input_list(NUM_POINTS, dim, MAX_INP_MAGNITUDE))

    setups = {HORNER: partial(setup_horner, coefficients, exponents)}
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
    functions = {}

    def measure_setup(name, setup) -> float:
        clear_cache()  # SymPy would reuse the results of the previous setup
        start = time.perf_counter()
        functions[name] = setup()
        return time.perf_counter() - start

    setup_times = measure_all(setups, measure_setup)

    expected = functions[HORNER](points)
    for fct in functions.values():
        np.testing.assert_allclose(fct(points), expected, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(fct(points[0]), expected[0], rtol=1e-9, atol=1e-11)

    single_point = measure_evaluation(functions, points[0])
    many_points = measure_evaluation(functions, points)
    return [
        SpeedResult(
            dim, len(exponents), m, setup_times[m], single_point[m], many_points[m]
        )
        for m in functions
    ]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def run_sweep() -> list[SpeedResult]:
    results = []
    for dim, max_degree in product(DIM_RANGE, DEGREE_RANGE):
        # the results do not depend on the other dimensions and degrees
        set_seed(100 * dim + max_degree)
        for args in rnd_settings_list(NR_POLYNOMIALS_SPEED_COMPARISON, dim, max_degree):
            if MIN_NUM_MONOMIALS <= len(args[0]) <= MAX_NUM_MONOMIALS:
                results += compare(*args)
        print(f"dim: {dim}, max. degree: {max_degree} done", flush=True)
    return results


def table(title: str, rows: list[list[str]]) -> str:
    lines = [f".. list-table:: {title}", "   :header-rows: 1", ""]
    for row in rows:
        for i, cell in enumerate(row):
            lines.append(f"   {'* -' if i == 0 else '  -'} {cell}".rstrip())
    return "\n".join(lines) + "\n"


def format_number(value: float) -> str:
    """rounds to two significant digits, the measurements are not more accurate"""
    return f"{float(f'{value:.1e}'):,.10g}"


def break_even(horner: SpeedResult, other: SpeedResult, attribute: str) -> str:
    """:return: the amount of evaluations after which the setup of the Horner factorisation has paid off"""
    eval_horner, eval_other = getattr(horner, attribute), getattr(other, attribute)
    if eval_other <= eval_horner:
        return "never"
    num_evals = compute_lucrativity(horner.setup, other.setup, eval_horner, eval_other)
    return format_number(max(1, num_evals))


def get_package_commit() -> str:
    """:return: the last commit which changed the package. Unlike the version it also identifies unreleased code"""

    def git(*args) -> str:
        cmd = ["git", *args, "--", "multivar_horner"]
        return subprocess.check_output(cmd, cwd=ROOT_DIR, text=True).strip()

    if git("status", "--porcelain"):
        raise RuntimeError("commit the changes of the package before measuring")
    return git("log", "-1", "--format=%H")


def get_cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            return re.search(r"model name\s*:\s*(.*)", f.read()).group(1)
    except (OSError, AttributeError):
        return platform.processor() or platform.machine()


def export_tables(results: list[list[SpeedResult]], commit: str) -> None:
    """
    :param results: the results of all methods for every polynomial
    :param commit: the measured version of the package
    """
    methods = [m for m in METHODS if m != NUMPY_POLYNOMIAL]
    times = [["polynomial", "query points", *methods]]
    pay_off = [["polynomial", "query points", *methods[1:]]]
    for poly_results in results:
        horner, *others = (r for r in poly_results if r.method in methods)
        name = f"{horner.dim} variables, {horner.num_monomials} monomials"
        for attribute, num_points, factor, unit in (
            ("single_point", 1, 1e6, "µs"),
            ("many_points", NUM_POINTS, 1e3, "ms"),
        ):
            values = [getattr(r, attribute) for r in (horner, *others)]
            cells = [f"{format_number(v * factor)} {unit}" for v in values]
            fastest = values.index(min(values))
            cells[fastest] = f"**{cells[fastest]}**"
            times.append([name, f"{num_points:,}", *cells])
            cells = [break_even(horner, r, attribute) for r in others]
            pay_off.append([name, f"{num_points:,}", *cells])

    sections = [
        f"Measured with ``multivar_horner`` at commit `{commit[:7]} <{COMMIT_URL}{commit}>`__, ``python {platform.python_version()}``, "
        f"``numpy {np.__version__}`` and ``sympy {sympy.__version__}``\n"
        f"on {get_cpu_name()} ({platform.system()}).\n",
        table("evaluation time", times),
        table(
            "amount of evaluations until the setup of ``multivar_horner`` has paid off",
            pay_off,
        ),
    ]
    OUTPUT_FILE.write_text("\n\n".join(sections), encoding="utf-8")
    print(f"exported the tables to {OUTPUT_FILE}")


def main():
    commit = get_package_commit()
    set_seed(0)
    # exclude costs which only occur once, e.g. of the first import
    compare(np.ones(2), all_possible_exponents(1, 1))

    results = []
    for dim, degree in TABLE_POLYNOMIALS:
        exponents = all_possible_exponents(dim, degree)
        exponents = exponents[exponents.sum(axis=1) <= degree]
        coefficients = rnd_input_list(1, len(exponents), MAX_COEFF_MAGNITUDE)[0]
        results.append(compare(coefficients, exponents))
    export_tables(results, commit)

    sweep_results = run_sweep()
    with open(SPEED_COMPARISON_PICKLE, "wb") as f:
        pickle.dump(sweep_results, f)
    print(f"exported the results of the sweep to {SPEED_COMPARISON_PICKLE}")


if __name__ == "__main__":
    main()
