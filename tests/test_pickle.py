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


@pytest.mark.parametrize("backend", ["c", "recipe"])
@pytest.mark.parametrize("old_tag", ["_old_v1", None])
def test_load_old_tag_does_not_poison_cache(
    backend, old_tag, cache, monkeypatch, tmp_path
):
    """loading a keep_tree=True export with an earlier or missing tag must not cache its tree"""
    from multivar_horner.classes.factorisation_processing import create_polynomial_node

    def unfactorised(exponents):
        return create_polynomial_node(exponents, np.arange(len(exponents)))

    # Build the current optimal factorisation once to know the expected op count
    expected_num_ops = HornerMultivarPolynomialOpt(*ARGS, rectify_input=True).num_ops
    shutil.rmtree(cache)
    cache.mkdir()

    # Export a polynomial with a strictly worse factorisation and an earlier (or missing) tag
    with monkeypatch.context() as patch:
        patch.setattr(
            HornerMultivarPolynomialOpt,
            "find_factorisation",
            staticmethod(unfactorised),
        )
        old_poly = HornerMultivarPolynomialOpt(
            *ARGS,
            rectify_input=True,
            keep_tree=True,
            compute_representation=True,
            store_numpy_recipe=(backend == "recipe"),
        )
        assert old_poly.num_ops > expected_num_ops
        old_repr = str(old_poly)
        old_num_ops = old_poly.num_ops
        path = str(tmp_path / "old_poly.pickle")
        instance_dict, slots = old_poly.__getstate__()
        if old_tag is None:
            slots.pop("_cache_file_tag", None)
        else:
            slots["_cache_file_tag"] = old_tag
        patch.setattr(
            HornerMultivarPolynomialOpt,
            "__getstate__",
            lambda self: (instance_dict, slots),
        )
        old_poly.export_pickle(path)

    shutil.rmtree(cache)
    cache.mkdir()
    if backend == "recipe":
        monkeypatch.setenv("PATH", str(tmp_path))

    loaded = load_pickle(path)
    assert not hasattr(loaded, "factorisation")
    assert loaded.num_ops == old_num_ops
    assert str(loaded) == old_repr
    assert loaded(X) == VALUE

    fresh = HornerMultivarPolynomialOpt(
        *ARGS,
        rectify_input=True,
        store_numpy_recipe=(backend == "recipe"),
    )
    if backend == "c":
        from multivar_horner.c_evaluation import read_c_num_ops

        assert fresh.c_file.exists()
        assert read_c_num_ops(fresh.c_file) == expected_num_ops
    else:
        assert fresh.recipe_file.exists()
        assert not fresh.c_file.exists()
    assert fresh.num_ops == expected_num_ops
    assert fresh(X) == VALUE


def test_export_current_tag_keeps_factorisation_tree(tmp_path):
    poly = HornerMultivarPolynomialOpt(*ARGS, rectify_input=True, keep_tree=True)
    loaded = export_and_load(poly, tmp_path)
    assert hasattr(loaded, "factorisation")
    assert loaded.factorisation_tree == poly.factorisation_tree
