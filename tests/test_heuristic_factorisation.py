"""tests for the best-of-three deterministic greedy heuristic factorisation"""

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes.factorisation_processing import create_polynomial_node
from multivar_horner.classes.heuristic_factorisation import (
    _build_factor_aware_greedy,
    _build_savings_greedy,
    _factorise,
    count_tree_ops,
    find_heuristic_factorisation,
)
from tests.helpers import check_numerical_errors

SAVINGS_WITNESS = np.array(
    [
        [1, 2, 1, 1],
        [2, 0, 0, 2],
        [2, 1, 4, 0],
        [4, 2, 4, 4],
        [4, 3, 0, 0],
        [4, 3, 2, 2],
    ],
    dtype=np.uint32,
)
FACTOR_AWARE_WITNESS = np.array(
    [
        [0, 2, 4, 1],
        [1, 1, 3, 1],
        [1, 4, 4, 0],
        [2, 2, 2, 4],
        [2, 4, 0, 3],
        [3, 4, 2, 3],
        [4, 1, 0, 1],
        [4, 2, 2, 2],
        [4, 3, 3, 3],
    ],
    dtype=np.uint32,
)


@pytest.mark.parametrize(
    "exponents",
    [
        [[0, 0, 0]],
        [[1, 0, 0]],
        [[0, 0, 0], [3, 0, 0]],
        [[1, 0, 1]],
        [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]],
        SAVINGS_WITNESS,
        FACTOR_AWARE_WITNESS,
    ],
)
def test_count_tree_ops_matches_num_ops(exponents, monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    exp = np.asarray(exponents, dtype=np.uint32)
    coeffs = np.arange(1.0, len(exp) + 1.0)
    poly = HornerMultivarPolynomial(
        coeffs, exp, rectify_input=True, keep_tree=True, store_c_instr=True
    )
    assert count_tree_ops(poly.factorisation_tree) == poly.num_ops
    poly._compile_recipes()
    assert count_tree_ops(poly.factorisation_tree) == poly.num_ops


def test_count_tree_ops_handles_uint32_max_exponents():
    max_exp = int(np.iinfo(np.uint32).max)
    single = np.array([[max_exp, max_exp]], dtype=np.uint32)
    assert count_tree_ops(find_heuristic_factorisation(single)) == 2 * max_exp
    # Exercises candidate enumeration and both greedy builders with large exponents.
    pair = np.array([[max_exp, 0], [max_exp, 1]], dtype=np.uint32)
    assert count_tree_ops(find_heuristic_factorisation(pair)) == max_exp + 1


def test_count_tree_ops_matches_random_polynomials(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    rng = np.random.default_rng(42)
    for _ in range(30):
        exp = np.unique(rng.integers(0, 5, size=(10, 4)), axis=0).astype(np.uint32)
        coeffs = rng.uniform(-1.0, 1.0, len(exp))
        poly = HornerMultivarPolynomial(
            coeffs, exp, rectify_input=True, keep_tree=True, store_numpy_recipe=True
        )
        assert count_tree_ops(poly.factorisation_tree) == poly.num_ops


def test_savings_greedy_strictly_beats_most_common():
    exp_tuples = tuple(map(tuple, SAVINGS_WITNESS.tolist()))
    idxs = tuple(range(len(exp_tuples)))
    old_ops = count_tree_ops(_factorise(SAVINGS_WITNESS, np.arange(len(exp_tuples))))
    savings_ops = count_tree_ops(_build_savings_greedy(exp_tuples, idxs))
    best_ops = count_tree_ops(find_heuristic_factorisation(SAVINGS_WITNESS))
    assert savings_ops == 23 < old_ops == 25
    assert best_ops <= savings_ops


def test_factor_aware_greedy_strictly_beats_other_strategies():
    exp_tuples = tuple(map(tuple, FACTOR_AWARE_WITNESS.tolist()))
    idxs = tuple(range(len(exp_tuples)))
    old_ops = count_tree_ops(
        _factorise(FACTOR_AWARE_WITNESS, np.arange(len(exp_tuples)))
    )
    savings_ops = count_tree_ops(_build_savings_greedy(exp_tuples, idxs))
    factor_aware_ops = count_tree_ops(_build_factor_aware_greedy(exp_tuples, idxs))
    best_ops = count_tree_ops(find_heuristic_factorisation(FACTOR_AWARE_WITNESS))
    assert factor_aware_ops == 33 < min(old_ops, savings_ops) == 34
    assert best_ops <= factor_aware_ops


def test_best_of_three_never_exceeds_most_common_ops():
    rng = np.random.default_rng(123)
    improved = 0
    for _ in range(120):
        n = int(rng.integers(2, 25))
        d = int(rng.integers(2, 5))
        exp = np.unique(rng.integers(0, 5, size=(n, d)), axis=0).astype(np.uint32)
        old_ops = count_tree_ops(_factorise(exp, np.arange(len(exp))))
        new_ops = count_tree_ops(find_heuristic_factorisation(exp))
        assert new_ops <= old_ops
        if new_ops < old_ops:
            improved += 1
    assert improved > 0


@pytest.mark.parametrize("exp", [SAVINGS_WITNESS, FACTOR_AWARE_WITNESS])
def test_evaluation_matches_exact_and_canonical(exp, monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    rng = np.random.default_rng(9)
    coeffs = rng.uniform(-2.0, 2.0, (len(exp), 1))
    poly = HornerMultivarPolynomial(
        coeffs, exp, rectify_input=True, store_c_instr=True, store_numpy_recipe=True
    )
    canonical = MultivarPolynomial(coeffs, exp, rectify_input=True)
    x = rng.uniform(-1.5, 1.5, exp.shape[1])
    check_numerical_errors(
        canonical,
        x,
        {
            "canonical": canonical(x),
            "c": poly._eval_c(x),
            "recipe": poly._eval_recipe(x, dtype=float),
        },
    )
    xc = x + 0.5j * rng.uniform(-1.0, 1.0, exp.shape[1])
    assert poly.eval_complex(xc) == pytest.approx(
        sum(coeffs[i, 0] * np.prod(xc ** exp[i]) for i in range(len(exp))),
        rel=1e-13,
    )


def test_factorisation_is_deterministic():
    first = find_heuristic_factorisation(FACTOR_AWARE_WITNESS)
    second = find_heuristic_factorisation(FACTOR_AWARE_WITNESS)
    assert first == second


def test_cache_file_tag_is_versioned_and_isolated(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))

    class InheritingHorner(HornerMultivarPolynomial):
        pass

    class CustomHorner(HornerMultivarPolynomial):
        @staticmethod
        def find_factorisation(exponents):
            return create_polynomial_node(exponents, np.arange(len(exponents)))

    coeffs = np.ones(len(SAVINGS_WITNESS))
    default = HornerMultivarPolynomial(
        coeffs,
        SAVINGS_WITNESS,
        rectify_input=True,
        store_c_instr=True,
        store_numpy_recipe=True,
    )
    inheriting = InheritingHorner(
        coeffs,
        SAVINGS_WITNESS,
        rectify_input=True,
        store_c_instr=True,
        store_numpy_recipe=True,
    )
    custom = CustomHorner(
        coeffs,
        SAVINGS_WITNESS,
        rectify_input=True,
        store_c_instr=True,
        store_numpy_recipe=True,
    )
    opt = HornerMultivarPolynomialOpt(
        np.ones(3),
        [[0, 2, 1], [1, 1, 1], [1, 0, 0]],
        rectify_input=True,
        store_numpy_recipe=True,
    )
    for attr in ("c_file", "c_file_compiled", "recipe_file"):
        assert "_heuristic_v2" in getattr(default, attr).name
        assert getattr(inheriting, attr) == getattr(default, attr)
        assert getattr(default, attr) != getattr(custom, attr)
        assert "_heuristic_v2" not in getattr(custom, attr).name
        assert "_heuristic_v2" not in getattr(opt, attr).name
