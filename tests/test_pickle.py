import shutil

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
    load_pickle,
)
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes import horner_poly
from multivar_horner.classes.factorisation_processing import create_polynomial_node

ARGS = ([1.0, 2.0, 3.0], [[1, 0], [1, 1], [1, 2]])
X = np.array([2.0, 3.0])
VALUE = 68.0
HORNER_CLASSES = [HornerMultivarPolynomial, HornerMultivarPolynomialOpt]


@pytest.fixture(autouse=True)
def cache(monkeypatch, tmp_path):
    path = tmp_path / "cache"
    path.mkdir()
    monkeypatch.setenv(CACHE_DIR_ENV, str(path))
    return path


def export_and_load(poly, tmp_path):
    path = str(tmp_path / "poly.pickle")
    poly.export_pickle(path)
    return load_pickle(path)


@pytest.mark.parametrize("evaluate_first", [False, True])
@pytest.mark.parametrize("keep_tree", [False, True])
@pytest.mark.parametrize("poly_class", HORNER_CLASSES)
def test_export_horner(poly_class, keep_tree, evaluate_first, tmp_path):
    poly = poly_class(
        *ARGS, rectify_input=True, compute_representation=True, keep_tree=keep_tree
    )
    if evaluate_first:
        assert poly(X) == VALUE
    loaded = export_and_load(poly, tmp_path)
    assert type(loaded) is poly_class
    assert loaded == poly
    assert loaded.num_ops == poly.num_ops
    assert str(loaded) == str(poly)
    assert loaded(X) == VALUE
    assert loaded.eval_complex(X.astype(np.complex128)) == VALUE
    # exporting must not affect the original
    assert poly(X) == VALUE


def test_export_regular(tmp_path):
    poly = MultivarPolynomial(*ARGS, rectify_input=True)
    assert export_and_load(poly, tmp_path)(X) == VALUE


@pytest.mark.parametrize("compiler", [True, False])
@pytest.mark.parametrize("keep_tree", [False, True])
@pytest.mark.parametrize("poly_class", HORNER_CLASSES)
def test_load_without_cache(
    poly_class, keep_tree, compiler, cache, monkeypatch, tmp_path
):
    poly = poly_class(
        *ARGS, rectify_input=True, keep_tree=keep_tree, store_c_instr=True
    )
    loaded = export_and_load(poly, tmp_path)
    shutil.rmtree(cache)
    cache.mkdir()
    if not compiler:
        monkeypatch.setenv("PATH", str(tmp_path))
    assert loaded(X) == VALUE
    assert loaded._use_c_eval == compiler
    assert loaded.c_file_compiled.exists() == compiler
    assert loaded(X) == VALUE


@pytest.mark.parametrize("poly_class", HORNER_CLASSES)
def test_change_coefficients_after_evaluation(poly_class):
    poly = poly_class(*ARGS, rectify_input=True)
    assert poly(X) == VALUE
    changed = poly.change_coefficients(np.ones((3, 1)))
    assert changed(X) == 26.0
    assert poly(X) == VALUE


class Unpicklable:
    def __reduce__(self):
        raise RuntimeError("cannot be pickled")


def test_failed_export_does_not_create_file(tmp_path):
    poly = MultivarPolynomial(*ARGS, rectify_input=True)
    poly.representation = Unpicklable()
    path = tmp_path / "poly.pickle"
    with pytest.raises(RuntimeError, match="cannot be pickled"):
        poly.export_pickle(str(path))
    assert not path.exists()


@pytest.mark.parametrize(
    "module, name",
    [
        ("multivar_horner.classes.factorisation", "HeuristicFactorisationRoot"),
        ("multivar_horner.classes.horner_poly", "RemovedClass"),
    ],
)
def test_load_removed_class(module, name, tmp_path):
    path = tmp_path / "poly.pickle"
    # pickle protocol 0: a reference to the class
    path.write_bytes(f"c{module}\n{name}\n.".encode())
    with pytest.raises(ValueError, match="incompatible version"):
        load_pickle(str(path))


@pytest.mark.parametrize("poly_class", HORNER_CLASSES)
def test_load_unknown_attribute(poly_class, monkeypatch, tmp_path):
    """must not return a polynomial which can not be evaluated"""
    poly = poly_class(*ARGS, rectify_input=True)
    instance_dict, slots = poly.__getstate__()
    # the name in version 3.3.0
    slots["use_c_eval"] = slots.pop("_use_c_eval")
    with monkeypatch.context() as patch:
        patch.setattr(poly_class, "__getstate__", lambda self: (instance_dict, slots))
        poly.export_pickle(str(tmp_path / "poly.pickle"))
    with pytest.raises(ValueError, match="incompatible version"):
        load_pickle(str(tmp_path / "poly.pickle"))


def clear(cache):
    shutil.rmtree(cache)
    cache.mkdir()


def export_outdated(path, cache, monkeypatch, old_tag, **kwargs):
    """exports a polynomial with a worse factorisation and an earlier (or missing) tag"""

    def unfactorised(exponents):
        return create_polynomial_node(exponents, np.arange(len(exponents)))

    # the instructions of the current factorisation must not be reused
    clear(cache)
    with monkeypatch.context() as patch:
        patch.setattr(
            HornerMultivarPolynomialOpt,
            "find_factorisation",
            staticmethod(unfactorised),
        )
        poly = HornerMultivarPolynomialOpt(*ARGS, **kwargs)
        instance_dict, slots = poly.__getstate__()
        if old_tag is None:
            del slots["_cache_file_tag"]
        else:
            slots["_cache_file_tag"] = old_tag
        patch.setattr(
            HornerMultivarPolynomialOpt,
            "__getstate__",
            lambda self: (instance_dict, slots),
        )
        poly.export_pickle(path)
    clear(cache)
    return poly


def assert_consistent(poly, expected):
    assert poly.num_ops == expected.num_ops
    assert str(poly) == str(expected)
    assert hasattr(poly, "factorisation") == hasattr(expected, "factorisation")
    if expected.keep_tree:
        assert poly.factorisation_tree == expected.factorisation_tree


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "old_poly.pickle")


@pytest.mark.parametrize("compute_representation", [False, True])
@pytest.mark.parametrize("is_cached", [False, True])
@pytest.mark.parametrize("compiler", [True, False])
@pytest.mark.parametrize("old_tag", ["_old_v1", None])
def test_load_old_tag_does_not_poison_cache(
    old_tag,
    compiler,
    is_cached,
    compute_representation,
    path,
    cache,
    monkeypatch,
    tmp_path,
):
    """evaluating an export with an earlier or missing tag must not cache its tree"""
    kwargs = {"keep_tree": True, "compute_representation": compute_representation}
    expected = HornerMultivarPolynomialOpt(*ARGS, **kwargs)
    old_poly = export_outdated(path, cache, monkeypatch, old_tag, **kwargs)
    assert old_poly.num_ops > expected.num_ops
    if not compiler:
        monkeypatch.setenv("PATH", str(tmp_path))
    if is_cached:
        HornerMultivarPolynomialOpt(*ARGS)

    loaded = load_pickle(path)
    assert_consistent(loaded, old_poly)
    assert loaded(X) == VALUE
    assert loaded._use_c_eval == compiler
    assert_consistent(loaded, expected)

    fresh = HornerMultivarPolynomialOpt(*ARGS)
    assert fresh.c_file.exists() == compiler
    assert fresh.recipe_file.exists() != compiler
    assert fresh.num_ops == expected.num_ops
    assert fresh(X) == VALUE
    # the instructions of the other evaluation method must belong to the same factorisation
    assert loaded.eval_complex(X.astype(np.complex128)) == VALUE
    assert_consistent(loaded, expected)


def test_load_old_tag_without_tree(path, cache, monkeypatch):
    kwargs = {"compute_representation": True}
    expected = HornerMultivarPolynomialOpt(*ARGS, keep_tree=True, **kwargs)
    old_poly = export_outdated(path, cache, monkeypatch, None, **kwargs)
    loaded = load_pickle(path)
    assert str(loaded) == str(old_poly)
    assert loaded(X) == VALUE
    assert loaded.num_ops == expected.num_ops
    assert str(loaded) == str(expected)


def test_load_old_tag_with_recipe(path, cache, monkeypatch, tmp_path):
    """an exported recipe can be evaluated without a compiler, but must not be cached"""
    kwargs = {"keep_tree": True, "compute_representation": True}
    expected = HornerMultivarPolynomialOpt(*ARGS, **kwargs)
    old_poly = export_outdated(
        path, cache, monkeypatch, None, store_numpy_recipe=True, **kwargs
    )
    loaded = load_pickle(path)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", str(tmp_path))
        assert loaded(X) == VALUE
        assert_consistent(loaded, old_poly)
        assert not list(cache.iterdir())
        assert HornerMultivarPolynomialOpt(*ARGS).num_ops == expected.num_ops

    # the outdated recipe must be replaced as well
    loaded = load_pickle(path)
    assert loaded(X) == VALUE
    assert_consistent(loaded, expected)
    assert loaded.eval_complex(X.astype(np.complex128)) == VALUE
    assert_consistent(loaded, expected)


def test_failed_compilation_keeps_outdated_state(path, cache, monkeypatch):
    kwargs = {"keep_tree": True, "compute_representation": True}
    old_poly = export_outdated(
        path, cache, monkeypatch, None, store_numpy_recipe=True, **kwargs
    )

    def fail(*args):
        raise ValueError("compilation failed")

    # fails after the C source file has already been created
    monkeypatch.setattr(horner_poly, "compile_c_file", fail)
    loaded = load_pickle(path)
    assert loaded(X) == VALUE
    assert_consistent(loaded, old_poly)


@pytest.mark.parametrize("copy_method", ["export", "change_coefficients"])
def test_copies_of_old_tag_stay_outdated(
    copy_method, path, cache, monkeypatch, tmp_path
):
    kwargs = {"keep_tree": True, "compute_representation": True}
    expected = HornerMultivarPolynomialOpt(*ARGS, **kwargs)
    old_poly = export_outdated(path, cache, monkeypatch, "_old_v1", **kwargs)
    loaded = load_pickle(path)
    if copy_method == "export":
        copied = export_and_load(loaded, tmp_path)
    else:
        copied = loaded.change_coefficients(ARGS[0], compute_representation=True)
    assert_consistent(copied, old_poly)
    assert copied(X) == VALUE
    assert_consistent(copied, expected)
    assert HornerMultivarPolynomialOpt(*ARGS).num_ops == expected.num_ops


def test_missing_tag_with_same_factorisation(path, cache):
    """the format of the string representation is not known any more after loading"""
    poly = HornerMultivarPolynomial(
        *ARGS, keep_tree=True, compute_representation=True, coeff_fmt_str="{:.3f}"
    )
    poly._is_outdated = True
    poly.export_pickle(path)
    clear(cache)
    loaded = load_pickle(path)
    assert loaded(X) == VALUE
    assert "3.000" in str(loaded)
    assert_consistent(loaded, poly)


def test_export_current_tag_keeps_factorisation_tree(tmp_path):
    poly = HornerMultivarPolynomialOpt(*ARGS, rectify_input=True, keep_tree=True)
    loaded = export_and_load(poly, tmp_path)
    assert hasattr(loaded, "factorisation")
    assert loaded.factorisation_tree == poly.factorisation_tree
