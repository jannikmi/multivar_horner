"""Reproducible benchmarks for ``HornerMultivarPolynomialStochastic``.

Run from the repository root::

    python -m scripts.stochastic_benchmark
"""

import itertools
import platform
import time

import numpy as np

from multivar_horner.classes.heuristic_factorisation import find_heuristic_factorisation
from multivar_horner.classes.optimal_factorisation import find_optimal_factorisation
from multivar_horner.classes.stochastic_factorisation import (
    count_tree_ops,
    find_stochastic_factorisation,
)


def sample_exponents(
    dim: int, max_exp: int, mon_range: tuple[int, int], count: int, seed: int
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    total = (max_exp + 1) ** dim
    polys: list[np.ndarray] = []
    if total <= 2000:
        all_monomials = np.array(
            list(itertools.product(range(max_exp + 1), repeat=dim)), dtype=np.uint32
        )
        for _ in range(count):
            k = int(rng.integers(mon_range[0], mon_range[1] + 1))
            idxs = rng.choice(
                len(all_monomials), size=min(k, len(all_monomials)), replace=False
            )
            polys.append(all_monomials[idxs])
    else:
        for _ in range(count):
            k = int(rng.integers(mon_range[0], mon_range[1] + 1))
            seen: set[tuple[int, ...]] = set()
            while len(seen) < k:
                seen.add(tuple(int(v) for v in rng.integers(0, max_exp + 1, size=dim)))
            polys.append(np.array(list(seen), dtype=np.uint32))
    return polys


def main() -> None:
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, "
        f"{platform.system()} {platform.machine()}"
    )
    regimes = [
        ("dim=3, exp<=3, 2..6 mon", 3, 3, (2, 6), 250, True, (100,)),
        ("dim=3, exp<=3, 20..40 mon", 3, 3, (20, 40), 30, False, (100, 300)),
        ("dim=4, exp<=4, 40..100 mon", 4, 4, (40, 100), 20, False, (100, 300)),
        ("dim=5, exp<=4, 100..200 mon", 5, 4, (100, 200), 10, False, (100, 300)),
    ]
    for label, dim, max_exp, mon_range, n, run_opt, budgets in regimes:
        polys = sample_exponents(dim, max_exp, mon_range, n, seed=101 + dim)
        greedy_ops: list[int] = []
        opt_ops: list[int] = []
        t_greedy = 0.0
        t_opt = 0.0
        for exp in polys:
            t0 = time.perf_counter()
            greedy_ops.append(count_tree_ops(find_heuristic_factorisation(exp)))
            t_greedy += time.perf_counter() - t0
            if run_opt:
                t0 = time.perf_counter()
                opt_ops.append(count_tree_ops(find_optimal_factorisation(exp)))
                t_opt += time.perf_counter() - t0

        mg = sum(greedy_ops) / n
        print(f"\n[{label}, n={n}]")
        print(f"  greedy: mean_ops={mg:.2f}, avg_ms={t_greedy / n * 1e3:.2f}")
        if run_opt:
            print(
                f"  opt:    mean_ops={sum(opt_ops) / n:.2f}, avg_ms={t_opt / n * 1e3:.2f}"
            )
        for budget in budgets:
            stoch_ops: list[int] = []
            t_stoch = 0.0
            for exp in polys:
                t0 = time.perf_counter()
                stoch_ops.append(
                    count_tree_ops(
                        find_stochastic_factorisation(
                            exp, max_iterations=budget, seed=0
                        )
                    )
                )
                t_stoch += time.perf_counter() - t0
            ms = sum(stoch_ops) / n
            pct = (mg - ms) / mg * 100.0
            better = sum(1 for s, g in zip(stoch_ops, greedy_ops) if s < g) / n * 100.0
            worse = sum(1 for s, g in zip(stoch_ops, greedy_ops) if s > g) / n * 100.0
            extra = ""
            if run_opt:
                le_opt = (
                    sum(1 for s, o in zip(stoch_ops, opt_ops) if s <= o) / n * 100.0
                )
                lt_opt = sum(1 for s, o in zip(stoch_ops, opt_ops) if s < o) / n * 100.0
                extra = f", <=opt={le_opt:.1f}%, <opt={lt_opt:.1f}%"
            print(
                f"  sls({budget}): mean_ops={ms:.2f} ({-pct:+.1f}%), avg_ms={t_stoch / n * 1e3:.2f}, "
                f"<greedy={better:.1f}%, >greedy={worse:.1f}%{extra}"
            )


if __name__ == "__main__":
    main()
