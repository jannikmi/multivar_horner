import os

import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
    helpers_fcts_numba,
)
from multivar_horner.cache import CACHE_DIR_ENV


@pytest.fixture(scope="session", autouse=True)
def evaluation_environment(tmp_path_factory):
    expected = os.environ.get("EXPECT_NUMBA")
    if expected is not None:
        assert helpers_fcts_numba.using_numba == (expected == "1")
    # Never reuse compiled instructions from another interpreter or architecture.
    with pytest.MonkeyPatch.context() as patch:
        cache = tmp_path_factory.mktemp("evaluation-cache")
        patch.setenv(CACHE_DIR_ENV, str(cache))
        yield


@pytest.fixture(params=["canonical", "c", "recipe", "optimal"])
def backend(request, monkeypatch, tmp_path):
    """:return: the name of the evaluation method and the polynomial class using it"""
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    if request.param == "recipe":
        # no compiler available
        monkeypatch.setenv("PATH", str(tmp_path))
    poly_class = {
        "canonical": MultivarPolynomial,
        "optimal": HornerMultivarPolynomialOpt,
    }.get(request.param, HornerMultivarPolynomial)
    return request.param, poly_class
