"""Compare the canonical form with the two real-valued Horner backends.

From the root of the repository, with gcc or cc on PATH:

    python -m pip install ".[numba]" matplotlib pandas scipy seaborn sympy
    python -m scripts.backend_comparison

This replaces docs/backend_comparison.inc and docs/_static/backend_comparison.png.
Run on an otherwise idle machine. The generated instructions are not reused.
"""

import os
import platform
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from multivar_horner import (
    HornerMultivarPolynomial,
    MultivarPolynomial,
    helpers_fcts_numba,
)
from multivar_horner.c_evaluation import get_compiler
from multivar_horner.cache import CACHE_DIR_ENV
from scripts.speed_comparison import (
    COMMIT_URL,
    ROOT_DIR,
    format_number,
    get_cpu_name,
    get_package_commit,
    measure_evaluation,
    table,
)
from scripts.time_to_first_result import (
    DIMENSIONS,
    MAX_DENSITY,
    NUM_MEASUREMENTS,
    NUM_SINGLE_POINTS,
    get_degree,
    measure_single_point,
    rnd_polynomial,
)
from tests.helpers import set_seed
from tests.plotting import plot_speed_results

NUMS_MONOMIALS = [5, 15, 50, 150, 500, 1500, 5000]
NUM_POLYNOMIALS = 5
NUM_POINTS = 1000
CANONICAL, RECIPE, C = "Canonical (Numba)", "Horner (Numba)", "Horner (C)"


def setup_recipe(coefficients, exponents):
    # Storing a recipe alone does not select it on a machine with a C compiler.
    poly = HornerMultivarPolynomial(coefficients, exponents, store_numpy_recipe=True)
    poly._use_c_eval = False
    return poly


def compare(dim: int, size: int, cache: Path) -> list[dict]:
    degree = get_degree(dim, size, MAX_DENSITY)
    coefficients, exponents = rnd_polynomial(dim, size, degree)
    points = np.random.uniform(-1, 1, (NUM_POINTS, dim))
    cache.mkdir()
    os.environ[CACHE_DIR_ENV] = str(cache)

    functions = {}
    first = {}
    values = {}
    for method, setup in (
        (CANONICAL, MultivarPolynomial),
        (RECIPE, setup_recipe),
        (C, HornerMultivarPolynomial),
    ):
        start = time.perf_counter()
        poly = setup(coefficients, exponents)
        value = poly(points[0])
        first[method] = time.perf_counter() - start
        functions[method] = poly
        values[method] = value

    if not functions[C]._use_c_eval or functions[RECIPE]._use_c_eval:
        raise RuntimeError("expected both the C and recipe backends")
    if functions[C].num_ops != functions[RECIPE].num_ops:
        raise AssertionError("the two Horner backends disagree on num_ops")

    expected = functions[CANONICAL](points)
    for method, poly in functions.items():
        for actual, reference in (
            (values[method], expected[0]),
            (
                [poly(x) for x in points[:NUM_SINGLE_POINTS]],
                expected[:NUM_SINGLE_POINTS],
            ),
            (poly(points), expected),
        ):
            np.testing.assert_allclose(
                actual,
                reference,
                rtol=1e-9,
                atol=1e-11,
                equal_nan=False,
                err_msg=method,
            )

    single = measure_single_point(functions, points)
    batch = measure_evaluation(functions, points, NUM_MEASUREMENTS)
    return [
        {
            "dim": dim,
            "size": size,
            "method": name,
            "num_ops": poly.num_ops,
            "first": first[name],
            "single": single[name],
            "batch": batch[name] / NUM_POINTS,
        }
        for name, poly in functions.items()
    ]


def run_speed_benchmark(cache: Path) -> list[dict]:
    if not helpers_fcts_numba.using_numba or numba.config.DISABLE_JIT:
        raise RuntimeError("enable Numba to compare the two backends")
    set_seed(90)
    compare(1, 2, cache / "warmup")
    results = []
    for dim in DIMENSIONS:
        for size in NUMS_MONOMIALS:
            for i in range(NUM_POLYNOMIALS):
                results.extend(compare(dim, size, cache / f"{dim}-{size}-{i}"))
            print(f"{dim} variables, {size} monomials done", flush=True)
    return results


def export_table(medians: pd.DataFrame, commit: str) -> None:
    rows = [
        ["Variables", "Monomials", "Canonical ops", "Horner ops", CANONICAL, RECIPE, C]
    ]
    for (dim, size), group in medians.groupby(["dim", "size"]):
        data = group.set_index("method")
        ops = [f"{int(data.loc[m, 'num_ops']):,}" for m in (CANONICAL, C)]
        times = [
            format_number(data.loc[m, "first"] * 1e3) for m in (CANONICAL, RECIPE, C)
        ]
        rows.append([str(dim), f"{size:,}", *ops, *times])

    compiler = subprocess.check_output(
        [get_compiler(), "--version"], text=True
    ).splitlines()[0]
    summary = (
        f"Measured with ``multivar_horner`` at commit `{commit[:7]} <{COMMIT_URL}{commit}>`__, "
        f"``Python {platform.python_version()}``, ``NumPy {np.__version__}``, ``Numba {numba.__version__}`` "
        f"and ``{compiler}`` on {get_cpu_name()} ({platform.system()} {platform.release()}).\n\n"
    )
    output = ROOT_DIR / "docs" / "backend_comparison.inc"
    output.write_text(
        summary
        + table("Multiplications per point and time to the first result (ms)", rows),
        encoding="utf-8",
        newline="\n",
    )


def main():
    commit = get_package_commit()
    # Windows does not allow deleting a loaded DLL. Let the worker exit
    # before the parent removes the cache, even when a comparison fails.
    with (
        tempfile.TemporaryDirectory() as cache,
        ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker,
    ):
        results = worker.submit(run_speed_benchmark, Path(cache)).result()

    medians = (
        pd.DataFrame(results)
        .groupby(["dim", "size", "method"], as_index=False)
        .median()
    )
    print(medians.to_string(index=False))
    export_table(medians, commit)
    plot_speed_results(medians, (CANONICAL, RECIPE, C), NUM_POINTS)


if __name__ == "__main__":
    main()
