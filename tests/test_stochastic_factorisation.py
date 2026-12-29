import itertools
import time

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    HornerMultivarPolynomialStochastic,
    MultivarPolynomial,
    load_pickle,
)
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes.stochastic_factorisation import (
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_SEED,
    count_tree_ops,
    find_stochastic_factorisation,
)

# x_2^2 x_3 + 2 x_1 x_2 x_3 + 3 x_1 (greedy factors out x_1 -> 6 ops, optimal -> 5 ops)
COEFFICIENTS = [1.0, 2.0, 3.0]
EXPONENTS = [[0, 2, 1], [1, 1, 1], [1, 0, 0]]
X = np.array([1.0, 2.0, 3.0])


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv(CACHE_DIR_ENV, str(cache))
    return cache


def test_count_tree_ops_matches_num_ops():
    rng = np.random.default_rng(7)
    all_monomials = np.array(
        list(itertools.product(range(4), repeat=3)), dtype=np.uint32
    )
    for _ in range(15):
        exponents = all_monomials[
            rng.choice(len(all_monomials), size=12, replace=False)
        ]
        coefficients = np.ones(len(exponents))
        for poly_cls in (HornerMultivarPolynomial, HornerMultivarPolynomialStochastic):
            poly = poly_cls(
                coefficients, exponents, keep_tree=True, store_numpy_recipe=True
            )
            assert count_tree_ops(poly.factorisation_tree) == poly.num_ops


def test_standalone_find_stochastic_factorisation():
    exp = np.array(EXPONENTS, dtype=np.uint32)
    tree = find_stochastic_factorisation(exp, max_iterations=50, seed=0)
    assert count_tree_ops(tree) == 5
    tree_zero = find_stochastic_factorisation(exp, max_iterations=0, seed=0)
    assert count_tree_ops(tree_zero) == 6


def test_beats_greedy_on_suboptimal_example():
    greedy = HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS)
    optimal = HornerMultivarPolynomialOpt(COEFFICIENTS, EXPONENTS)
    stoch = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=50, seed=0
    )
    assert greedy.num_ops == 6
    assert optimal.num_ops == 5
    assert stoch.num_ops == 5
    assert stoch(X) == 27.0


def test_search_loop_improves_over_deterministic_baselines():
    rng = np.random.default_rng(42)
    all_monomials = np.array(
        list(itertools.product(range(4), repeat=3)), dtype=np.uint32
    )
    beat_greedy = 0
    beat_zero_iter = 0
    for _ in range(30):
        exponents = all_monomials[
            rng.choice(len(all_monomials), size=15, replace=False)
        ]
        coefficients = np.ones(len(exponents))
        greedy = HornerMultivarPolynomial(
            coefficients, exponents, store_numpy_recipe=True
        )
        zero_iter = HornerMultivarPolynomialStochastic(
            coefficients, exponents, max_iterations=0, store_numpy_recipe=True
        )
        stoch = HornerMultivarPolynomialStochastic(
            coefficients,
            exponents,
            max_iterations=60,
            seed=0,
            store_numpy_recipe=True,
        )
        canonical = MultivarPolynomial(coefficients, exponents)
        assert stoch.num_ops <= zero_iter.num_ops <= greedy.num_ops <= canonical.num_ops
        if stoch.num_ops < greedy.num_ops:
            beat_greedy += 1
        if stoch.num_ops < zero_iter.num_ops:
            beat_zero_iter += 1
    assert beat_greedy > 0
    assert beat_zero_iter > 0


def test_monotonic_in_max_iterations_for_fixed_seed():
    rng = np.random.default_rng(123)
    all_monomials = np.array(
        list(itertools.product(range(4), repeat=4)), dtype=np.uint32
    )
    for _ in range(15):
        exponents = all_monomials[
            rng.choice(len(all_monomials), size=25, replace=False)
        ]
        ops = [
            count_tree_ops(
                find_stochastic_factorisation(exponents, max_iterations=iters, seed=0)
            )
            for iters in (0, 40, 80, 120)
        ]
        assert ops == sorted(ops, reverse=True)


def test_reproducible_and_cache_isolated_by_config(isolated_cache):
    p1 = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=40, seed=123, keep_tree=True
    )
    p2 = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=40, seed=123, keep_tree=True
    )
    assert p1.factorisation_tree == p2.factorisation_tree
    assert p1.num_ops == p2.num_ops
    assert p1.c_file == p2.c_file
    assert p1.recipe_file == p2.recipe_file
    assert p1.c_file.parent == isolated_cache

    diff_seed = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=40, seed=456
    )
    diff_iters = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=80, seed=123
    )
    greedy = HornerMultivarPolynomial(COEFFICIENTS, EXPONENTS)
    optimal = HornerMultivarPolynomialOpt(COEFFICIENTS, EXPONENTS)

    assert (
        len(
            {
                p1.c_file,
                diff_seed.c_file,
                diff_iters.c_file,
                greedy.c_file,
                optimal.c_file,
            }
        )
        == 5
    )
    assert (
        len(
            {
                p1.recipe_file,
                diff_seed.recipe_file,
                diff_iters.recipe_file,
                greedy.recipe_file,
                optimal.recipe_file,
            }
        )
        == 5
    )

    # Zero-budget runs ignore seed and share one deterministic cache entry
    z1 = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=0, seed=1
    )
    z2 = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=0, seed=999
    )
    z3 = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_time=-0.0, seed=None
    )
    assert z1.c_file == z2.c_file == z3.c_file
    assert z1.num_ops == z2.num_ops == z3.num_ops == 6
    assert z3.max_time == 0.0


def test_nondeterministic_modes_use_ephemeral_cache(isolated_cache):
    time_bounded = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_time=0.05, seed=0, store_numpy_recipe=True
    )
    assert time_bounded.recipe_file.parent != isolated_cache
    assert time_bounded.c_file.parent != isolated_cache
    assert time_bounded(X) == 27.0

    n1 = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=10, seed=None, store_numpy_recipe=True
    )
    n2 = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=10, seed=None, store_numpy_recipe=True
    )
    assert n1.seed is None and n2.seed is None
    assert n1._effective_seed != n2._effective_seed
    assert n1.recipe_file.parent != isolated_cache
    assert n1(X) == n2(X) == 27.0


def test_max_time_stops_early():
    rng = np.random.default_rng(0)
    all_monomials = np.array(
        list(itertools.product(range(4), repeat=4)), dtype=np.uint32
    )
    exponents = all_monomials[rng.choice(len(all_monomials), size=30, replace=False)]
    t0 = time.perf_counter()
    poly = HornerMultivarPolynomialStochastic(
        np.ones(len(exponents)),
        exponents,
        max_iterations=1_000_000,
        max_time=0.03,
        seed=0,
        store_numpy_recipe=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert (
        poly.num_ops <= MultivarPolynomial(np.ones(len(exponents)), exponents).num_ops
    )


def test_budget_defaults_and_numpy_integers():
    default_poly = HornerMultivarPolynomialStochastic(COEFFICIENTS, EXPONENTS)
    assert default_poly.max_iterations == DEFAULT_MAX_ITERATIONS
    assert default_poly.max_time is None
    assert default_poly.seed == DEFAULT_SEED

    np_poly = HornerMultivarPolynomialStochastic(
        COEFFICIENTS,
        EXPONENTS,
        max_iterations=np.int64(20),  # type: ignore[arg-type]
        seed=np.int64(0),  # type: ignore[arg-type]
    )
    assert isinstance(np_poly.max_iterations, int) and np_poly.max_iterations == 20
    assert isinstance(np_poly.seed, int) and np_poly.seed == 0
    assert np_poly(X) == 27.0


@pytest.mark.parametrize(
    "kwargs, exc_type",
    [
        ({"max_iterations": -1}, ValueError),
        ({"max_iterations": True}, TypeError),
        ({"max_iterations": np.bool_(True)}, TypeError),
        ({"max_iterations": 1.5}, TypeError),
        ({"max_time": -0.1}, ValueError),
        ({"max_time": float("-inf")}, ValueError),
        ({"max_time": float("nan")}, ValueError),
        ({"max_time": float("inf")}, ValueError),
        ({"max_time": 10**400}, ValueError),
        ({"max_time": True}, TypeError),
        ({"max_time": "0.1"}, TypeError),
        ({"seed": False}, TypeError),
        ({"seed": np.bool_(False)}, TypeError),
        ({"seed": "0"}, TypeError),
    ],
)
def test_invalid_options_raise(kwargs, exc_type):
    with pytest.raises(exc_type):
        HornerMultivarPolynomialStochastic(COEFFICIENTS, EXPONENTS, **kwargs)
    with pytest.raises(exc_type):
        find_stochastic_factorisation(np.array(EXPONENTS, dtype=np.uint32), **kwargs)


def test_trivial_and_deep_univariate_polynomials():
    for exp in ([[0, 0]], [[2, 3]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]):
        coeffs = np.arange(1, len(exp) + 1, dtype=float)
        poly = HornerMultivarPolynomialStochastic(coeffs, exp, max_iterations=20)
        canon = MultivarPolynomial(coeffs, exp)
        x = np.array([2.0, -1.0, 3.0])[: poly.dim]
        assert poly.num_ops <= canon.num_ops
        assert poly(x) == canon(x)

    # Iterative tree construction avoids recursion limit on moderate-depth chains
    chain = np.arange(200, dtype=np.uint32).reshape(-1, 1)
    tree = find_stochastic_factorisation(chain, max_iterations=10, seed=0)
    assert count_tree_ops(tree) <= int(np.sum(chain))


def test_pickle_change_coefficients_and_derivatives_preserve_options(tmp_path):
    for seed in (9, None):
        poly = HornerMultivarPolynomialStochastic(
            COEFFICIENTS, EXPONENTS, max_iterations=35, seed=seed
        )
        path = str(tmp_path / f"stoch_{seed}.pickle")
        poly.export_pickle(path)
        loaded = load_pickle(path)
        assert type(loaded) is HornerMultivarPolynomialStochastic
        assert loaded.max_iterations == 35
        assert loaded.seed == seed
        assert loaded(X) == 27.0

    poly = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=35, max_time=0.5, seed=9
    )
    changed = poly.change_coefficients([2.0, 1.0, 1.0])
    assert type(changed) is HornerMultivarPolynomialStochastic
    assert changed.max_iterations == 35
    assert changed.max_time == 0.5
    assert changed.seed == 9

    deriv = poly.get_partial_derivative(2)
    grad = poly.get_gradient()
    assert type(deriv) is HornerMultivarPolynomialStochastic
    assert all(type(d) is HornerMultivarPolynomialStochastic for d in grad)
    assert deriv.max_iterations == 35
    assert deriv.max_time == 0.5
    assert deriv.seed == 9
    # d/dx_2 (x_2^2 x_3 + 2 x_1 x_2 x_3 + 3 x_1) = 2 x_2 x_3 + 2 x_1 x_3
    assert deriv(X) == 2 * 2.0 * 3.0 + 2 * 1.0 * 3.0

    override = poly.get_partial_derivative(2, max_iterations=10, seed=1)
    assert override.max_iterations == 10
    assert override.seed == 1


def test_change_coefficients_preserves_ephemeral_cache(monkeypatch):
    for kwargs in ({"max_iterations": 15, "seed": None}, {"max_time": 0.05, "seed": 0}):
        poly = HornerMultivarPolynomialStochastic(COEFFICIENTS, EXPONENTS, **kwargs)
        orig_c_file = poly.c_file_compiled

        def unexpected_factorisation(self):
            pytest.fail("change_coefficients should reuse the ephemeral cache")

        with monkeypatch.context() as patch:
            patch.setattr(
                HornerMultivarPolynomialStochastic,
                "_compute_factorisation",
                unexpected_factorisation,
            )
            changed = poly.change_coefficients([2.0, 1.0, 1.0])
            assert changed.c_file_compiled == orig_c_file
            assert changed(X) == 2.0 * 12.0 + 1.0 * 6.0 + 1.0 * 1.0

        assert np.isclose(poly.eval_complex(X.astype(np.complex128)), 27.0)


def test_custom_subclass_cache_tag():
    from multivar_horner.classes.factorisation_processing import create_polynomial_node

    class CustomStoch(HornerMultivarPolynomialStochastic):
        @staticmethod
        def find_factorisation(exponents):
            return create_polynomial_node(exponents, np.arange(len(exponents)))

    p1 = CustomStoch(COEFFICIENTS, EXPONENTS, max_iterations=10, seed=1)
    p2 = CustomStoch(COEFFICIENTS, EXPONENTS, max_iterations=50, seed=99)
    default = HornerMultivarPolynomialStochastic(
        COEFFICIENTS, EXPONENTS, max_iterations=10, seed=1
    )
    assert p1.c_file == p2.c_file
    assert p1.c_file != default.c_file
