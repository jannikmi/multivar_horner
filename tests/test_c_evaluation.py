import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, c_evaluation
from multivar_horner.classes import horner_poly


@pytest.fixture
def poly(monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    # 2 + 3 x_1 x_2^2
    return HornerMultivarPolynomial(
        [2.0, 3.0], [[0, 0], [1, 2]], rectify_input=True, store_c_instr=True
    )


def test_evaluation_does_not_modify_the_input(poly):
    x = np.array([2.0, 5.0])
    x.flags.writeable = False
    assert [poly._eval_c(x) for _ in range(3)] == [152.0] * 3
    assert x.tolist() == [2.0, 5.0]
    assert poly.coefficients.flatten().tolist() == [2.0, 3.0]


@pytest.mark.parametrize(
    "x",
    [
        np.array([2.0, -1.0, 5.0, -1.0])[::2],
        np.array([5.0, 2.0])[::-1],
        np.array([2.0, 5.0], dtype=np.dtype(np.float64).newbyteorder()),
    ],
    ids=["strided", "reversed", "swapped-byte-order"],
)
def test_memory_layout_of_query_point(poly, x):
    assert poly._eval_c(x) == 152.0


def test_memory_layout_of_coefficients(poly):
    coefficients = np.array([[2.0, -1.0], [3.0, -1.0]])[:, :1]
    assert not coefficients.flags.c_contiguous
    changed = poly.change_coefficients(coefficients)
    assert changed._eval_c(np.array([2.0, 5.0])) == 152.0


def test_optimisation_does_not_change_the_results(monkeypatch, tmp_path):
    rng = np.random.default_rng(7)
    exponents = np.unique(rng.integers(0, 6, size=(200, 4)), axis=0)
    coefficients = rng.uniform(-1, 1, len(exponents))
    # differences are rare: many query points are required
    query_points = rng.uniform(-1, 1, size=(10_000, 4))
    results = []
    for flags in (("-O0", "-ffp-contract=off"), c_evaluation.COMPILER_FLAGS):
        cache = tmp_path / flags[0]
        cache.mkdir()
        monkeypatch.setattr(horner_poly, "PATH2CACHE", cache)
        monkeypatch.setattr(c_evaluation, "COMPILER_FLAGS", flags)
        poly = HornerMultivarPolynomial(
            coefficients, exponents, rectify_input=True, store_c_instr=True
        )
        results.append([poly._eval_c(x) for x in query_points])
    np.testing.assert_array_equal(*results)
