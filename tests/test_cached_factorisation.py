"""the factorisation must be available on demand, independent of the state of the cache"""

import pickle

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, HornerMultivarPolynomialOpt
from multivar_horner.classes import horner_poly

ARGS = ([5.0, 1.0, 2.0, 3.0], [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]])
X = np.array([-2.0, 3.0, 1.0])
P_X = -29.0
NUM_OPS = 7

pytestmark = pytest.mark.parametrize(
    "poly_class", [HornerMultivarPolynomial, HornerMultivarPolynomialOpt]
)


@pytest.fixture(params=["c", "c_source", "recipe", "recipe_fallback"])
def build(request, monkeypatch, tmp_path):
    """constructs polynomials with an initially empty cache"""
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(horner_poly, "PATH2CACHE", cache)
    backend = request.param
    if backend == "recipe_fallback":
        # no compiler available
        monkeypatch.setenv("PATH", str(tmp_path))

    def construct(poly_class, **kwargs):
        poly = poly_class(
            *ARGS, rectify_input=True, store_numpy_recipe=backend == "recipe", **kwargs
        )
        if backend.startswith("c"):
            assert poly.c_file_compiled.exists() and not poly.recipe_file.exists()
        else:
            assert poly.recipe_file.exists() and not poly.c_file_compiled.exists()
        if backend == "c_source":
            # only the C source remains cached
            poly.c_eval_fct  # load the library before deleting it
            poly.c_file_compiled.unlink()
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
            assert str(poly) == ""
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
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    kwargs = {"rectify_input": True, "store_numpy_recipe": True}
    poly = poly_class(*ARGS, **kwargs)
    recipe, num_ops, length, root_idx = pickle.loads(poly.recipe_file.read_bytes())
    content = (recipe, num_ops, length + 1, root_idx + 1)
    poly.recipe_file.write_bytes(pickle.dumps(content))
    reused = poly_class(*ARGS, keep_tree=True, **kwargs)
    assert reused.value_array_length == length + 1
    assert reused.root_value_idx == root_idx + 1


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
