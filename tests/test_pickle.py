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
from multivar_horner.classes.horner_poly import RENAMED_ATTRIBUTES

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


@pytest.mark.parametrize("compiler", [True, False])
def test_load_renamed_attributes(compiler, monkeypatch, tmp_path):
    """up to version 3.3.0 these attributes were public"""
    if not compiler:
        monkeypatch.setenv("PATH", str(tmp_path))
    poly = HornerMultivarPolynomial(*ARGS, rectify_input=True, store_numpy_recipe=True)
    instance_dict, slots = poly.__getstate__()
    old_slots = {
        name[1:] if name[1:] in RENAMED_ATTRIBUTES else name: value
        for name, value in slots.items()
    }
    assert {"recipe", "use_c_eval", "root_value_idx"} <= set(old_slots)
    loaded = object.__new__(HornerMultivarPolynomial)
    loaded.__setstate__((instance_dict, old_slots))
    assert loaded == poly
    assert loaded(X) == VALUE
    assert loaded.eval_complex(X.astype(np.complex128)) == VALUE


@pytest.mark.parametrize(
    "module, error",
    [
        ("multivar_horner.classes.factorisation", ValueError),
        ("some_other_missing_module", ModuleNotFoundError),
    ],
)
def test_load_removed_module(module, error, tmp_path):
    path = tmp_path / "poly.pickle"
    # pickle protocol 0: a reference to the class ``Root`` of the module
    path.write_bytes(f"c{module}\nRoot\n.".encode())
    with pytest.raises(error) as exc_info:
        load_pickle(str(path))
    assert ("converting-exported" in str(exc_info.value)) == (error is ValueError)
