import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, c_evaluation
from multivar_horner.cache import CACHE_DIR_ENV


@pytest.fixture
def poly(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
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


def test_only_squares_use_multiplication(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    poly = HornerMultivarPolynomial([1.0], [[1, 2, 3]], store_c_instr=True)
    source = poly.get_c_instructions()
    assert "x[1]*x[1]" in source
    assert source.count("pow(") == 1
    assert "pow(x[2],3)" in source
    assert poly.num_ops == 6
    assert poly._eval_c(np.array([2.0, -3.0, -4.0])) == -1152.0


def test_square_special_values(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    poly = HornerMultivarPolynomial([1.0], [[2]], store_c_instr=True)
    limits = np.finfo(float)
    points = np.array(
        [0.0, -0.0, -1.5, limits.tiny, 2.0**-537, limits.max, np.inf, -np.inf, np.nan]
    )
    with np.errstate(over="ignore", under="ignore"):
        expected = np.square(points)
    batch = points[:, None]
    single = np.array([poly._eval_c(point) for point in batch])
    for result in (single, poly._eval_c(batch)):
        np.testing.assert_array_equal(result, expected)
        assert not np.signbit(result[expected == 0]).any()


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
        monkeypatch.setenv(CACHE_DIR_ENV, str(cache))
        monkeypatch.setattr(c_evaluation, "COMPILER_FLAGS", flags)
        poly = HornerMultivarPolynomial(
            coefficients, exponents, rectify_input=True, store_c_instr=True
        )
        results.append([poly._eval_c(x) for x in query_points])
    np.testing.assert_array_equal(*results)
