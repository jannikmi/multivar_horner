"""the factorisation must be available on demand, independent of the state of the cache"""

import pickle
import shutil

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, HornerMultivarPolynomialOpt
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes.factorisation_processing import create_polynomial_node

ARGS = ([5.0, 1.0, 2.0, 3.0], [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]])
X = np.array([-2.0, 3.0, 1.0])
P_X = -29.0
NUM_OPS = 7

pytestmark = pytest.mark.parametrize(
    "poly_class", [HornerMultivarPolynomial, HornerMultivarPolynomialOpt]
)


@pytest.fixture(params=["c", "c_source", "recipe", "recipe_fallback"])
def build(request, monkeypatch, tmp_path_factory):
    """constructs polynomials with an initially empty cache"""
    cache = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv(CACHE_DIR_ENV, str(cache))
    backend = request.param
    if backend == "recipe_fallback":
        # no compiler available
        monkeypatch.setenv("PATH", str(cache))

    def construct(poly_class, **kwargs):
        poly = poly_class(
            *ARGS, rectify_input=True, store_numpy_recipe=backend == "recipe", **kwargs
        )
        if backend.startswith("c"):
            assert poly.c_file_compiled.exists() and not poly.recipe_file.exists()
        else:
            assert poly.recipe_file.exists() and not poly.c_file_compiled.exists()
        if backend == "c_source":
            # Windows cannot unlink a loaded library. Keep this instance usable
            # and give the next constructor only the source, not the library.
            poly._eval_fct  # noqa: B018 load the library before switching caches
            source_only = tmp_path_factory.mktemp("source-only")
            shutil.copy(poly.c_file, source_only)
            monkeypatch.setenv(CACHE_DIR_ENV, str(source_only))
            assert list(source_only.iterdir()) == [poly.c_file]
        return poly

    return construct


def check_evaluation(poly):
    assert poly.num_ops == NUM_OPS
    assert poly._eval_recipe(X, dtype=float) == P_X
    assert poly.num_ops == NUM_OPS
    assert poly(X) == P_X


@pytest.mark.parametrize("compute_representation", [False, True])
@pytest.mark.parametrize("keep_tree", [False, True])
def test_factorisation_independent_of_cache(
    poly_class, keep_tree, compute_representation, build
):
    kwargs = {
        "keep_tree": keep_tree,
        "compute_representation": compute_representation,
    }
    fresh = build(poly_class, **kwargs)
    reused = build(poly_class, **kwargs)
    for poly in (fresh, reused):
        assert hasattr(poly, "factorisation") == keep_tree
        if keep_tree:
            assert poly.factorisation_tree == poly.find_factorisation(poly.exponents)
            assert len(poly.factor_container.scalar_factors) > 0
        if compute_representation:
            assert str(poly).startswith(f"[#ops={NUM_OPS}] p(x) = x_")
        else:
            assert str(poly) == f"[#ops={NUM_OPS}] p(x)"
    assert str(fresh) == str(reused)

    if keep_tree:
        # the representation can be computed later on
        for poly in (fresh, reused):
            updated = poly.change_coefficients(
                [6.0, 1.0, 2.0, 3.0], rectify_input=True, compute_representation=True
            )
            assert str(updated).startswith(f"[#ops={NUM_OPS}] p(x) = x_")
            assert str(updated).endswith(" + 6.0")
    for poly in (fresh, reused):
        check_evaluation(poly)


def test_cache_avoids_factorisation(poly_class, build, monkeypatch):
    build(poly_class)

    def unexpected_factorisation(self):
        pytest.fail("cached instructions should not require factorisation")

    with monkeypatch.context() as patch:
        patch.setattr(poly_class, "_compute_factorisation", unexpected_factorisation)
        reused = build(poly_class)
        assert reused.num_ops == NUM_OPS
    check_evaluation(reused)


def test_cached_recipe_properties_take_precedence(poly_class, monkeypatch, tmp_path):
    """the cached recipe may belong to a different factorisation, e.g. of another version"""
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    kwargs = {"rectify_input": True, "store_numpy_recipe": True}
    poly = poly_class(*ARGS, **kwargs)
    recipe, num_ops, length, root_idx = pickle.loads(poly.recipe_file.read_bytes())
    content = (recipe, num_ops, length + 1, root_idx + 1)
    poly.recipe_file.write_bytes(pickle.dumps(content))
    reused = poly_class(*ARGS, keep_tree=True, **kwargs)
    assert reused._value_array_length == length + 1
    assert reused._root_value_idx == root_idx + 1


def test_cached_recipe_of_different_factorisation(poly_class, monkeypatch, tmp_path):
    """compiling C instructions must not affect the evaluation of an already loaded recipe"""
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    kwargs = {"rectify_input": True, "store_numpy_recipe": True}

    def find_different_factorisation(exponents):
        # do not factorise, reversed order -> the value is stored at a different address
        idxs = np.arange(len(exponents))[::-1]
        return create_polynomial_node(exponents[idxs], idxs)

    with monkeypatch.context() as patch:
        patch.setattr(
            poly_class, "find_factorisation", staticmethod(find_different_factorisation)
        )
        other = poly_class(*ARGS, **kwargs)
    poly = poly_class(*ARGS, **kwargs)
    assert poly._root_value_idx == other._root_value_idx == len(ARGS[0]) - 1
    assert not poly.c_file.exists()

    assert poly(X) == P_X  # computes the factorisation and compiles C instructions
    assert poly.c_file.exists()
    assert poly._root_value_idx == other._root_value_idx
    assert poly._value_array_length == other._value_array_length
    # NOTE: complex powers are not exact with Numba
    assert poly.eval_complex(X.astype(np.complex128)) == pytest.approx(P_X)


def test_representation_of_multiple_polynomials(poly_class, build):
    """the representation of all polynomials sharing the exponents is independent of the cache"""
    kwargs = {"keep_tree": True, "compute_representation": True}
    fresh, reused = build(poly_class, **kwargs), build(poly_class, **kwargs)
    coefficients = np.column_stack((ARGS[0], [6.0, 7.0, 8.0, 9.0]))
    representations = [
        str(p.change_coefficients(coefficients, compute_representation=True))
        for p in (fresh, reused)
    ]
    assert representations[0] == representations[1]
    assert "5.0" in representations[0] and "9.0" in representations[0]


def test_custom_factorisation_does_not_share_cache(poly_class, monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))

    class Unfactorised(poly_class):
        @staticmethod
        def find_factorisation(exponents):
            return create_polynomial_node(exponents, np.arange(len(exponents)))

    class Derived(Unfactorised):
        pass

    default = poly_class(*ARGS)
    custom = Unfactorised(*ARGS)
    assert custom.num_ops > default.num_ops
    assert custom.c_file != default.c_file
    assert custom.recipe_file != default.recipe_file
    assert Derived(*ARGS).c_file == custom.c_file
    assert custom(X) == default(X) == P_X
