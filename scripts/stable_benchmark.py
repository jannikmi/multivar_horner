"""Reproducible numerical error benchmarks for ``HornerMultivarPolynomialStable``.

Run from the repository root::

    python -m scripts.stable_benchmark
"""

import itertools
import os
import platform
import tempfile
import time

import numpy as np
import sympy

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialStable,
    MultivarPolynomial,
)
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes.stable_factorisation import (
    compute_monomial_weights,
    compute_running_error_bound,
)
from multivar_horner.constants import FLOAT_DTYPE
from tests.helpers import eval_exact, numerical_error


def run_regime(name, cases, scale=None):
    errs_c = []
    errs_g = []
    errs_s = []
    bnds_g = []
    bnds_s = []
    ops_g = []
    ops_s = []
    t_g = 0.0
    t_s = 0.0
    with tempfile.TemporaryDirectory() as cache_dir:
        old_cache = os.environ.get(CACHE_DIR_ENV)
        os.environ[CACHE_DIR_ENV] = cache_dir
        try:
            for coeff, exp, pts in cases:
                poly_c = MultivarPolynomial(coeff, exp, rectify_input=True)
                t0 = time.perf_counter()
                poly_g = HornerMultivarPolynomial(
                    coeff,
                    exp,
                    rectify_input=True,
                    keep_tree=True,
                    store_numpy_recipe=True,
                )
                t_g += time.perf_counter() - t0
                t0 = time.perf_counter()
                poly_s = HornerMultivarPolynomialStable(
                    coeff,
                    exp,
                    rectify_input=True,
                    input_scale=scale,
                    keep_tree=True,
                    store_numpy_recipe=True,
                )
                t_s += time.perf_counter() - t0

                w = compute_monomial_weights(exp, coeff, input_scale=scale)
                bnds_g.append(compute_running_error_bound(poly_g.factorisation_tree, w))
                bnds_s.append(compute_running_error_bound(poly_s.factorisation_tree, w))
                ops_g.append(poly_g.num_ops)
                ops_s.append(poly_s.num_ops)

                for x in pts:
                    expected, _ = eval_exact(x, coeff, exp)
                    if expected == 0:
                        continue
                    ae = abs(expected)
                    errs_c.append(
                        float(numerical_error(float(poly_c.eval(x)), expected) / ae)
                    )
                    errs_g.append(
                        float(
                            numerical_error(
                                float(poly_g._eval_recipe(x, dtype=FLOAT_DTYPE)),
                                expected,
                            )
                            / ae
                        )
                    )
                    errs_s.append(
                        float(
                            numerical_error(
                                float(poly_s._eval_recipe(x, dtype=FLOAT_DTYPE)),
                                expected,
                            )
                            / ae
                        )
                    )
        finally:
            if old_cache is None:
                os.environ.pop(CACHE_DIR_ENV, None)
            else:
                os.environ[CACHE_DIR_ENV] = old_cache

    print(f"\n[{name}, evals={len(errs_g)}]")
    print(
        f"  canonical: med={np.median(errs_c):.2e}, p90={np.percentile(errs_c, 90):.2e}"
    )
    print(
        f"  greedy:    med={np.median(errs_g):.2e}, p90={np.percentile(errs_g, 90):.2e}, "
        f"bnd={np.mean(bnds_g):.2f}, ops={np.mean(ops_g):.1f}, ms={t_g / len(cases) * 1e3:.2f}"
    )
    print(
        f"  stable:    med={np.median(errs_s):.2e}, p90={np.percentile(errs_s, 90):.2e}, "
        f"bnd={np.mean(bnds_s):.2f}, ops={np.mean(ops_s):.1f}, ms={t_s / len(cases) * 1e3:.2f}"
    )


def main() -> None:
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"{platform.system()} {platform.machine()}"
    )
    rng = np.random.default_rng(7)
    all_e3 = np.array(list(itertools.product(range(5), repeat=3)), dtype=np.uint32)
    sc = np.array([100.0, 1.0, 0.01])
    cases_aniso = [
        (
            rng.uniform(-1, 1, (50, 1)),
            all_e3[rng.choice(len(all_e3), 50, replace=False)],
            rng.uniform(-1, 1, (10, 3)) * sc,
        )
        for _ in range(30)
    ]
    run_regime(
        "Anisotropic x=[100,1,0.01], dim=3, deg<=4, 50 mon", cases_aniso, scale=sc
    )

    all_e3_5 = np.array(list(itertools.product(range(6), repeat=3)), dtype=np.uint32)
    cases_cancel = [
        (
            rng.choice([-1.0, 1.0], (60, 1)) * 10.0 ** rng.uniform(-4, 4, (60, 1)),
            all_e3_5[rng.choice(len(all_e3_5), 60, replace=False)],
            rng.uniform(0.9, 1.1, (10, 3)),
        )
        for _ in range(25)
    ]
    run_regime("Near-1 + wide 10^[-4,4], dim=3, deg<=5, 60 mon", cases_cancel)

    all_e4 = np.array(list(itertools.product(range(6), repeat=4)), dtype=np.uint32)
    cases_wide = [
        (
            rng.choice([-1.0, 1.0], (100, 1)) * 10.0 ** rng.uniform(-8, 8, (100, 1)),
            all_e4[rng.choice(len(all_e4), 100, replace=False)],
            rng.uniform(-1, 1, (10, 4)),
        )
        for _ in range(20)
    ]
    run_regime("Wide 10^[-8,8], dim=4, deg<=5, 100 mon", cases_wide)

    x_s, y_s = sympy.symbols("x y")
    poly_s = sympy.Poly((x_s - 1.0) ** 6 * (y_s - 1.0) ** 4, x_s, y_s)
    exps_w, coeffs_w = zip(*poly_s.terms())
    exp_w = np.array(exps_w, dtype=np.uint32)
    coeff_w = np.array([float(c) for c in coeffs_w]).reshape(-1, 1)
    pts_w = rng.uniform(0.98, 1.02, (50, 2))
    run_regime("(x-1)^6 (y-1)^4 near (1,1)", [(coeff_w, exp_w, pts_w)])


if __name__ == "__main__":
    main()
