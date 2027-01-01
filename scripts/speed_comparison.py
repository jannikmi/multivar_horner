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
    set_seed,
)
from tests.plotting import METHOD_LABELS, compute_lucrativity
from tests.references import (
    NUMPY,
    NUMPY_POLYNOMIAL,
    SYMPY,
    SYMPY_HORNER,
    get_reference_setups,
)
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
NUM_POINTS = 10_000
MIN_DURATION = 0.01  # in seconds, per measurement
NUM_MEASUREMENTS = 5

HORNER = "multivar_horner"
METHODS = [HORNER, SYMPY, SYMPY_HORNER, NUMPY, NUMPY_POLYNOMIAL]


def setup_horner(coefficients, exponents):
    # do not reuse cached instructions: include the factorisation and the compilation
    with tempfile.TemporaryDirectory() as cache:
        os.environ[CACHE_DIR_ENV] = cache
        poly = HornerMultivarPolynomial(coefficients, exponents)
        poly(np.zeros(poly.dim))  # load the compiled functions
        assert poly._use_c_eval, "a C compiler is required"
    return poly


def get_call_count(fct, x) -> int:
    """:return: the amount of calls required for a measurement of sufficient duration"""
    number = 1
    while (duration := timeit.timeit(partial(fct, x), number=number)) < MIN_DURATION:
        number = max(2 * number, ceil(number * MIN_DURATION / max(duration, 1e-9)))
    return number


def measure_all(
    functions: dict,
    measure,
    num_measurements: int = NUM_MEASUREMENTS,
    max_duration: float = inf,
) -> dict[str, float]:
    """:return: the fastest of several measurements for every function

    :param max_duration: in seconds. Do not repeat measurements after this time has been spent on a function
    NOTE: alternates between the functions. Otherwise a temporarily slower machine only affects some of them
    """
    fastest = dict.fromkeys(functions, inf)
    spent = dict.fromkeys(functions, 0.0)
    for _ in range(num_measurements):
        for name, fct in functions.items():
            if spent[name] > max_duration:
                continue
            start = time.perf_counter()
            fastest[name] = min(fastest[name], measure(name, fct))
            spent[name] += time.perf_counter() - start
    return fastest


def measure_evaluation(
    functions: dict,
    x: np.ndarray,
    num_measurements: int = NUM_MEASUREMENTS,
    max_duration: float = inf,
) -> dict[str, float]:
    numbers = {name: get_call_count(fct, x) for name, fct in functions.items()}

    def measure(name, fct) -> float:
        return timeit.timeit(partial(fct, x), number=numbers[name]) / numbers[name]

    return measure_all(functions, measure, num_measurements, max_duration)


def compare(coefficients: np.ndarray, exponents: np.ndarray) -> list[SpeedResult]:
    """:return: the results of all methods"""
    dim = exponents.shape[1]
    coefficients = coefficients.flatten()
    points = np.array(rnd_input_list(NUM_POINTS, dim, MAX_INP_MAGNITUDE))

    setups = {
        HORNER: partial(setup_horner, coefficients, exponents),
        **get_reference_setups(coefficients, exponents),
    }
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
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            return platform.processor() or platform.machine()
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
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    times = [["polynomial", "query points", *labels]]
    pay_off = [["polynomial", "query points", *labels[1:]]]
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
        (
            f"Measured with ``multivar_horner`` at commit `{commit[:7]} <{COMMIT_URL}{commit}>`__, ``python {platform.python_version()}``, "
            f"``numpy {np.__version__}`` and ``sympy {sympy.__version__}``\n"
            f"on {get_cpu_name()} ({platform.system()}).\n"
        ),
        table("evaluation time", times),
        table(
            "amount of evaluations until the setup of ``HornerMultivarPolynomial`` has paid off",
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
