import itertools

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    HornerMultivarPolynomialStable,
    MultivarPolynomial,
    load_pickle,
)
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes.factorisation_data import (
    FactorisedNode,
    Monomial,
    PolynomialNode,
    ScalarFactor,
)
from multivar_horner.classes.heuristic_factorisation import find_heuristic_factorisation
from multivar_horner.classes.stable_factorisation import (
    compute_monomial_weights,
    compute_running_error_bound,
    find_stable_factorisation,
)
from multivar_horner.constants import FLOAT_DTYPE
from tests.helpers import eval_exact, numerical_error

FLOAT_INFO = np.finfo(FLOAT_DTYPE)
EXPONENTS = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]
COEFFICIENTS = [1.0, 1e6, 1e-6, 2.0]
X = np.array([1.0, 1.0, 1.0])


@pytest.fixture(autouse=True)
def isolated_cache(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv(CACHE_DIR_ENV, str(cache))
    return cache


def test_running_error_bound_manual_and_leaf_order():
    # Leaf: c_0 + c_1 x_1 + c_2 x_2 (weights: [1e6, 1.0, 1e-6])
    weights = np.array([1e6, 1.0, 1e-6])
    desc = PolynomialNode((Monomial(0, None), Monomial(1, None), Monomial(2, None)))
    asc = PolynomialNode((Monomial(2, None), Monomial(1, None), Monomial(0, None)))

    # desc: m=1e6, e=0; m=1e6+1, e=1e6+1; m=1e6+1+1e-6, e=2e6+2+1e-6
    assert compute_running_error_bound(desc, weights) == pytest.approx(2e6 + 2.0 + 1e-6)
    # asc: m=1e-6, e=0; m=1+1e-6, e=1+1e-6; m=1e6+1+1e-6, e=1e6+2+2e-6
    assert compute_running_error_bound(asc, weights) == pytest.approx(1e6 + 2.0 + 2e-6)
    assert compute_running_error_bound(asc, weights) < compute_running_error_bound(
        desc, weights
    )

    # Internal node: x_1^2 * (c_0) + c_1
    w2 = np.array([10.0, 5.0])
    tree = FactorisedNode(
        factor=ScalarFactor(0, 2),
        factorised=PolynomialNode((Monomial(0, None),)),
        remainder=PolynomialNode((Monomial(1, None),)),
    )
    # eps(x_1^2) = 1 => e_prod = 0 + (1 + 1) * 10 = 20; add remainder => m=15, e=20+0+15=35
    assert compute_running_error_bound(tree, w2) == pytest.approx(35.0)


def test_bound_never_exceeds_greedy_and_improves_on_batch():
    rng = np.random.default_rng(7)
    all_e = np.array(list(itertools.product(range(5), repeat=3)), dtype=np.uint32)
    improvements = 0
    for _ in range(30):
        exponents = all_e[rng.choice(len(all_e), size=30, replace=False)]
        coefficients = rng.choice([-1.0, 1.0], (30, 1)) * 10.0 ** rng.uniform(
            -6, 6, (30, 1)
        )
        weights = compute_monomial_weights(exponents, coefficients)
        greedy_tree = find_heuristic_factorisation(exponents)
        stable_tree = find_stable_factorisation(exponents, coefficients)
        b_greedy = compute_running_error_bound(greedy_tree, weights)
        b_stable = compute_running_error_bound(stable_tree, weights)
        assert b_stable <= b_greedy + 1e-12 * max(1.0, b_greedy)
        if b_stable < b_greedy * (1.0 - 1e-6):
            improvements += 1
    assert improvements > 0


def test_lower_median_error_on_wide_magnitude_and_anisotropic():
    rng = np.random.default_rng(7)
    all_e = np.array(list(itertools.product(range(5), repeat=3)), dtype=np.uint32)
    scale = np.array([100.0, 1.0, 0.01])

    errs_greedy = []
    errs_stable = []
    for _ in range(25):
        exponents = all_e[rng.choice(len(all_e), size=40, replace=False)]
        coefficients = rng.choice([-1.0, 1.0], (40, 1)) * 10.0 ** rng.uniform(
            -4, 4, (40, 1)
        )
        p_g = HornerMultivarPolynomial(coefficients, exponents, store_numpy_recipe=True)
        p_s = HornerMultivarPolynomialStable(
            coefficients, exponents, input_scale=scale, store_numpy_recipe=True
        )
        pts = rng.uniform(-1.0, 1.0, (8, 3)) * scale
        for x in pts:
            expected, _ = eval_exact(x, coefficients, exponents)
            if expected == 0:
                continue
            ae = abs(expected)
            errs_greedy.append(
                float(
                    numerical_error(
                        float(p_g._eval_recipe(x, dtype=FLOAT_DTYPE)), expected
                    )
                    / ae
                )
            )
            errs_stable.append(
                float(
                    numerical_error(
                        float(p_s._eval_recipe(x, dtype=FLOAT_DTYPE)), expected
                    )
                    / ae
                )
            )
    assert np.median(errs_stable) <= np.median(errs_greedy)


def test_extreme_magnitudes_weights_and_eval():
    exponents = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.uint32)
    for coeffs in (
        [FLOAT_INFO.max, -FLOAT_INFO.max, 1.0],
        [FLOAT_INFO.smallest_subnormal] * 3,
        [1e-100, 1.0, 1e100],
        [0.0, 0.0, 0.0],
    ):
        w = compute_monomial_weights(exponents, np.array(coeffs))
        assert np.all(np.isfinite(w))
        assert np.max(w) == pytest.approx(1.0)
        poly = HornerMultivarPolynomialStable(coeffs, exponents)
        val = poly([0.5, -0.5])
        assert np.isfinite(val)


def test_cache_isolation_and_hit(isolated_cache, monkeypatch):
    p_a = HornerMultivarPolynomialStable(
        [1.0, 1e8, 1e-8, 1.0], EXPONENTS, store_numpy_recipe=True
    )
    p_b = HornerMultivarPolynomialStable(
        [1e8, 1e-8, 1.0, 1.0], EXPONENTS, store_numpy_recipe=True
    )
    p_scaled = HornerMultivarPolynomialStable(
        [1.0, 1e8, 1e-8, 1.0],
        EXPONENTS,
        input_scale=[100.0, 1.0, 0.01],
        store_numpy_recipe=True,
    )
    greedy = HornerMultivarPolynomial([1.0, 1e8, 1e-8, 1.0], EXPONENTS)
    optimal = HornerMultivarPolynomialOpt([1.0, 1e8, 1e-8, 1.0], EXPONENTS)

    assert (
        len(
            {
                p_a.recipe_file,
                p_b.recipe_file,
                p_scaled.recipe_file,
                greedy.recipe_file,
                optimal.recipe_file,
            }
        )
        == 5
    )
    assert p_a.recipe_file.parent == isolated_cache

    # Same exact weights hit cache and avoid recomputing factorisation
    def unexpected_factorisation(self):
        pytest.fail("cached instructions should not require factorisation")

    with monkeypatch.context() as patch:
        patch.setattr(
            HornerMultivarPolynomialStable,
            "_compute_factorisation",
            unexpected_factorisation,
        )
        p_hit = HornerMultivarPolynomialStable(
            [1.0, 1e8, 1e-8, 1.0], EXPONENTS, store_numpy_recipe=True
        )
        assert p_hit.recipe_file == p_a.recipe_file

    # Near-tie weights that differ past 10 significant digits must NOT collide
    tie_exp = [[0, 0], [1, 0], [0, 1]]
    t1 = HornerMultivarPolynomialStable(
        [1.0, 0.5, 0.5 + 1e-12], tie_exp, keep_tree=True, store_numpy_recipe=True
    )
    t2 = HornerMultivarPolynomialStable(
        [1.0, 0.5 + 1e-12, 0.5], tie_exp, keep_tree=True, store_numpy_recipe=True
    )
    assert t1.recipe_file != t2.recipe_file
    assert t1.factorisation_tree != t2.factorisation_tree

    # C instructions are also isolated per weight profile
    c1 = HornerMultivarPolynomialStable(
        [1.0, 1e8, 1e-8, 1.0], EXPONENTS, store_c_instr=True
    )
    c2 = HornerMultivarPolynomialStable(
        [1e8, 1e-8, 1.0, 1.0], EXPONENTS, store_c_instr=True
    )
    assert c1.c_file != c2.c_file
    assert c1.c_file_compiled != c2.c_file_compiled


@pytest.mark.parametrize(
    "scale, exc_type",
    [
        (0.0, ValueError),
        (-1.0, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (10**400, ValueError),
        (True, TypeError),
        (np.bool_(True), TypeError),
        ("1.0", TypeError),
        (1 + 2j, TypeError),
        ([1.0, 2.0], ValueError),
        ([[1.0, 2.0, 3.0]], ValueError),
        ([1.0, 0.0, 2.0], ValueError),
        ([1.0, -2.0, 3.0], ValueError),
        ([1.0, True, 3.0], TypeError),
        (bytearray(b"abc"), TypeError),
        (memoryview(b"abc"), TypeError),
        (np.array([True, 1.0, 2.0], dtype=object), TypeError),
        (np.array(["1.0", "2.0", "3.0"], dtype=object), TypeError),
        (np.array([10**400, 1.0, 2.0], dtype=object), ValueError),
    ],
)
def test_invalid_input_scale_raises(scale, exc_type):
    with pytest.raises(exc_type):
        HornerMultivarPolynomialStable(COEFFICIENTS, EXPONENTS, input_scale=scale)


def test_nonfinite_coefficients_rejected():
    exponents = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.uint32)
    for bad in ([np.nan, 1.0, 2.0], [np.inf, 1.0, 2.0], [-np.inf, 1.0, 2.0]):
        with pytest.raises(ValueError, match="finite"):
            compute_monomial_weights(exponents, np.array(bad))
        with pytest.raises(ValueError, match="finite"):
            HornerMultivarPolynomialStable(bad, exponents)


def test_compute_monomial_weights_exact_values():
    exponents = np.array([[0, 0], [1, 0], [0, 2]], dtype=np.uint32)
    coeffs = np.array([1.0, 4.0, 3.0])
    scale = np.array([2.0, 3.0])
    # Expected magnitudes: 1, 4*(2/2)=4, 3*(9/3)=9 => normalized: [1/9, 4/9, 1.0]
    w = compute_monomial_weights(exponents, coeffs, input_scale=scale)
    np.testing.assert_allclose(w, [1.0 / 9.0, 4.0 / 9.0, 1.0], rtol=1e-14)


def test_running_error_bound_remainder_none_and_monomial_factor():
    from multivar_horner.classes.factorisation_data import MonomialFactor

    # x_1 * (c_0 * x_2^2 * x_3)  (remainder=None)
    w = np.array([2.0])
    mf = MonomialFactor((ScalarFactor(1, 2), ScalarFactor(2, 1)))
    tree = FactorisedNode(
        factor=ScalarFactor(0, 1),
        factorised=PolynomialNode((Monomial(0, mf),)),
        remainder=None,
    )
    # eps(mf) = (2-1) + eps(x_2^2) + eps(x_3) = 1 + 1 + 0 = 2 => e_leaf = (2+1)*2 = 6
    # eps(x_1) = 0 => e_prod = 6 + (0+1)*2 = 8
    assert compute_running_error_bound(tree, w) == pytest.approx(8.0)


def test_scalar_input_scale_multi_poly_change_coeffs_derivative_pickle(tmp_path):
    multi_coeffs = np.column_stack((COEFFICIENTS, [1e-4, 2.0, 1e4, -1.0]))
    poly = HornerMultivarPolynomialStable(
        multi_coeffs, EXPONENTS, input_scale=2.0, keep_tree=True
    )
    assert np.array_equal(poly.input_scale, np.array([2.0, 2.0, 2.0]))
    expected = MultivarPolynomial(multi_coeffs, EXPONENTS)(X)
    np.testing.assert_allclose(poly(X), expected, rtol=1e-12)
    np.testing.assert_allclose(
        poly.eval_complex(X.astype(np.complex128)), expected, rtol=1e-12
    )

    changed = poly.change_coefficients([2.0, 1.0, 3.0, 4.0])
    assert type(changed) is HornerMultivarPolynomialStable
    assert changed(X) == 10.0

    in_place = poly.change_coefficients([1.0, 2.0, 3.0, 4.0], in_place=True)
    assert in_place is poly
    assert in_place(X) == 10.0

    deriv = poly.get_partial_derivative(2)
    grad = poly.get_gradient()
    assert type(deriv) is HornerMultivarPolynomialStable
    assert all(type(d) is HornerMultivarPolynomialStable for d in grad)
    np.testing.assert_array_equal(deriv.input_scale, poly.input_scale)

    path = str(tmp_path / "stable.pickle")
    poly.export_pickle(path)
    loaded = load_pickle(path)
    assert type(loaded) is HornerMultivarPolynomialStable
    assert loaded == poly
    assert loaded(X) == 10.0


def test_custom_subclass_does_not_fragment_cache():
    from multivar_horner.classes.factorisation_processing import create_polynomial_node

    class CustomStable(HornerMultivarPolynomialStable):
        @staticmethod
        def find_factorisation(exponents):
            return create_polynomial_node(exponents, np.arange(len(exponents)))

    p1 = CustomStable([1.0, 1e6, 1e-6, 1.0], EXPONENTS)
    p2 = CustomStable([1e6, 1.0, 1.0, 1e-6], EXPONENTS)
    default = HornerMultivarPolynomialStable([1.0, 1e6, 1e-6, 1.0], EXPONENTS)
    assert p1.c_file == p2.c_file
    assert p1.c_file != default.c_file


def test_find_factorisation_rejects_mismatched_exponents():
    poly = HornerMultivarPolynomialStable(COEFFICIENTS, EXPONENTS)
    with pytest.raises(ValueError, match="matching the stored weights"):
        poly.find_factorisation(np.array([[0, 0, 0]], dtype=np.uint32))
