"""tests for the best-of-three deterministic greedy heuristic factorisation"""

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes.factorisation_processing import (
    count_tree_ops,
    create_polynomial_node,
)
from multivar_horner.classes.heuristic_factorisation import (
    _build_greedy,
    _factorise,
    _sparse_terms,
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
    terms = _sparse_terms(SAVINGS_WITNESS)
    old_ops = count_tree_ops(_factorise(SAVINGS_WITNESS, np.arange(len(terms))))
    savings_ops = count_tree_ops(_build_greedy(terms, reuse_aware=False))
    best_ops = count_tree_ops(find_heuristic_factorisation(SAVINGS_WITNESS))
    assert savings_ops == 23 < old_ops == 25
    assert best_ops <= savings_ops


def test_factor_aware_greedy_strictly_beats_other_strategies():
    terms = _sparse_terms(FACTOR_AWARE_WITNESS)
    old_ops = count_tree_ops(_factorise(FACTOR_AWARE_WITNESS, np.arange(len(terms))))
    savings_ops = count_tree_ops(_build_greedy(terms, reuse_aware=False))
    factor_aware_ops = count_tree_ops(_build_greedy(terms, reuse_aware=True))
    best_ops = count_tree_ops(find_heuristic_factorisation(FACTOR_AWARE_WITNESS))
    assert factor_aware_ops == 33 < min(old_ops, savings_ops) == 34
    assert best_ops <= factor_aware_ops


@pytest.mark.parametrize("reuse_aware", [False, True])
def test_greedy_ignores_unused_dimensions_without_renumbering(reuse_aware):
    # Include a constant and leave a large gap between the active variables.
    small = np.vstack((np.zeros_like(FACTOR_AWARE_WITNESS[:1]), FACTOR_AWARE_WITNESS))
    sparse = np.zeros((len(small), 1000), dtype=np.uint32)[:, ::-1]
    dims = [2, 501, 725, 999]
    sparse[:, dims] = small
    terms = _sparse_terms(sparse)
    assert terms[0] == {}
    assert sum(map(len, terms.values())) == np.count_nonzero(small)
    sparse_tree = _build_greedy(terms, reuse_aware=reuse_aware)
    compact_tree = _build_greedy(_sparse_terms(small), reuse_aware=reuse_aware)
    assert count_tree_ops(sparse_tree) == count_tree_ops(compact_tree)
    # Both strategies start from the same terms, not the previous one's remainder.
    assert terms == _sparse_terms(sparse)
    assert sparse_tree.factor.dimension == dims[compact_tree.factor.dimension]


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


def test_tie_keeps_most_common_factorisation():
    exps = np.array([[1, 2], [1, 3]], dtype=np.uint32)
    common = _factorise(exps, np.arange(len(exps)))
    savings = _build_greedy(_sparse_terms(exps), reuse_aware=False)
    assert savings != common
    assert count_tree_ops(savings) == count_tree_ops(common)
    assert find_heuristic_factorisation(exps) == common


def test_savings_greedy_can_win_without_reuse_bonus():
    exps = np.array([[1, 2, 2], [2, 4, 3], [4, 0, 3], [4, 3, 3]], dtype=np.uint32)
    assert count_tree_ops(_factorise(exps, np.arange(len(exps)))) == 16
    assert count_tree_ops(_build_greedy(_sparse_terms(exps), reuse_aware=True)) == 17
    assert count_tree_ops(find_heuristic_factorisation(exps)) == 15


def test_deep_sparse_winner_can_be_compiled_and_represented(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    # The savings strategy pulls out a different high power for each pair.
    # The old tree is shallow but the cheaper one has over 1000 remainders.
    n = 1010
    i = np.arange(n)
    exps = np.zeros((2 * n, n + 40), dtype=np.uint32)
    exps[2 * i, 2 * (i % 20)] = 1
    exps[2 * i + 1, 2 * (i % 20) + 1] = 1
    exps[2 * i, 40 + i] = 64
    exps[2 * i + 1, 40 + i] = 65
    poly = HornerMultivarPolynomial(
        np.ones(2 * n), exps, store_numpy_recipe=True, compute_representation=True
    )
    assert poly.num_ops < count_tree_ops(_factorise(exps, np.arange(len(exps))))
    assert poly(np.ones(exps.shape[1])) == 2 * n
    assert str(poly).count("(") == str(poly).count(")")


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
