import copy
import pickle
import subprocess

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
from multivar_horner.c_evaluation import get_compiler
from multivar_horner.classes import horner_poly

EXPONENTS = np.array([[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]], dtype=np.uint32)
COEFFS_2D = np.array(
    [
        [5.0, -1.0, 2.0, 0.0],
        [1.0, 3.0, 0.0, -2.5],
        [2.0, 0.5, -4.0, 1.5],
        [3.0, -2.0, 1.0, 0.75],
    ],
    dtype=np.float64,
)


def expected_values(x, coeffs):
    x1, x2, x3 = x.T
    monomials = np.stack(
        [np.ones_like(x1), x1**3 * x2, x1**2 * x3, x1 * x2 * x3], axis=-1
    )
    return monomials @ coeffs


def random_points(num_points, dtype=np.float64):
    rng = np.random.default_rng(42)
    x = rng.uniform(-2, 2, size=(num_points, 3)).astype(dtype)
    if dtype is np.complex128:
        x += 1j * rng.uniform(-2, 2, size=x.shape)
    return x


@pytest.fixture(params=["canonical", "c", "recipe", "optimal"])
def backend(request, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    if request.param == "recipe":
        monkeypatch.setenv("PATH", str(tmp_path))
    poly_class = {
        "canonical": MultivarPolynomial,
        "optimal": HornerMultivarPolynomialOpt,
    }.get(request.param, HornerMultivarPolynomial)
    return request.param, poly_class


def test_single_column_stays_scalar_and_1d(backend):
    mode, poly_class = backend
    coeffs = COEFFS_2D[:, :1].copy()
    poly = poly_class(coeffs, EXPONENTS)
    if mode in ("c", "recipe"):
        assert poly.use_c_eval == (mode == "c")

    x1 = random_points(1)[0]
    val = poly.eval(x1)
    assert np.ndim(val) == 0
    np.testing.assert_allclose(val, expected_values(x1[None, :], coeffs)[0, 0])

    x_many = random_points(5)
    vals = poly.eval(x_many)
    assert vals.shape == (5,)
    np.testing.assert_allclose(vals, expected_values(x_many, coeffs)[:, 0])


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_multiple_polynomials_single_and_many_points(backend, k, dtype):
    mode, poly_class = backend
    coeffs = COEFFS_2D[:, :k].copy()
    # the canonical form has no factorisation tree
    kwargs = {} if mode == "canonical" else {"keep_tree": True}
    poly = poly_class(coeffs, EXPONENTS, compute_representation=True, **kwargs)
    if mode in ("c", "recipe"):
        assert poly.use_c_eval == (mode == "c")
    assert poly.num_polynomials == k

    evaluate = poly.eval if dtype is np.float64 else poly.eval_complex
    coeffs_before = coeffs.copy()

    # Single query point -> shape (k,)
    x1 = random_points(1, dtype)[0]
    got1 = evaluate(x1)
    assert got1.shape == (k,)
    assert got1.dtype == dtype
    np.testing.assert_allclose(
        got1, expected_values(x1[None, :], coeffs)[0], rtol=1e-12, atol=1e-12
    )

    # Multiple query points -> shape (M, k)
    for num_points in (0, 1, 10):
        x_many = random_points(num_points, dtype)
        got = evaluate(x_many)
        assert got.shape == (num_points, k)
        assert got.dtype == dtype
        np.testing.assert_allclose(
            got, expected_values(x_many, coeffs), rtol=1e-12, atol=1e-12
        )

    # Original coefficients must remain unmodified.
    np.testing.assert_array_equal(poly.coefficients, coeffs_before)


def read_only(arr):
    arr = arr.copy()
    arr.flags.writeable = False
    return arr


def unaligned(arr):
    buffer = np.zeros(arr.nbytes + 1, dtype=np.uint8)
    view = buffer[1:].view(arr.dtype).reshape(arr.shape)
    view[:] = arr
    return view


@pytest.mark.parametrize(
    "convert",
    [
        np.asfortranarray,
        lambda arr: np.repeat(arr, 2, axis=0)[::2],
        lambda arr: np.repeat(arr, 2, axis=-1)[..., ::2],
        read_only,
        unaligned,
        lambda arr: arr.astype(arr.dtype.newbyteorder()),
    ],
    ids=["fortran", "rows", "columns", "read-only", "unaligned", "byte-order"],
)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("k", [1, 3])
def test_unusual_arrays(backend, convert, dtype, k):
    _, poly_class = backend
    coeffs = COEFFS_2D[:, :k].copy()
    x = random_points(5, dtype)
    expected = expected_values(x, coeffs)
    if k == 1:
        expected = expected[:, 0]
    for poly_coeffs, points in (
        (coeffs, convert(x)),
        (convert(coeffs), x),
        (convert(coeffs), convert(x)),
    ):
        poly = poly_class(poly_coeffs, EXPONENTS)
        evaluate = poly.eval if dtype is np.float64 else poly.eval_complex
        np.testing.assert_allclose(evaluate(points), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            evaluate(convert(x[0])), expected[0], rtol=1e-12, atol=1e-12
        )


def test_constant_polynomial_multiple_columns(backend, tmp_path):
    _, poly_class = backend
    coeffs = np.array([[2.0, -3.5, 7.25]], dtype=np.float64)
    exponents = np.array([[0, 0]], dtype=np.uint32)
    poly = poly_class(coeffs, exponents)

    x1 = np.array([1.2, -3.4], dtype=np.float64)
    np.testing.assert_allclose(poly.eval(x1), coeffs[0])

    x_many = np.array([[0.0, 0.0], [1.0, 2.0], [-5.0, 6.0]], dtype=np.float64)
    np.testing.assert_allclose(poly.eval(x_many), np.repeat(coeffs, 3, axis=0))

    if poly_class is HornerMultivarPolynomial and poly.use_c_eval:
        compiler = get_compiler()
        subprocess.run(
            [compiler, "-std=gnu89", "-fsyntax-only", str(poly.c_file)],
            check=True,
            capture_output=True,
            text=True,
        )


def test_change_coefficients_switches_num_polynomials(backend):
    _, poly_class = backend
    poly = poly_class(COEFFS_2D[:, :1].copy(), EXPONENTS)
    x = random_points(3)

    poly_multi = poly.change_coefficients(
        COEFFS_2D[:, :3].copy(), compute_representation=True
    )
    assert poly_multi.num_polynomials == 3
    np.testing.assert_allclose(
        poly_multi.eval(x), expected_values(x, COEFFS_2D[:, :3]), rtol=1e-12
    )

    poly_single = poly_multi.change_coefficients(
        [1.0, 2.0, 3.0, 4.0], rectify_input=True
    )
    assert poly_single.num_polynomials == 1
    assert np.ndim(poly_single.eval(x[0])) == 0


def test_partial_derivative_and_pickle(backend):
    _, poly_class = backend
    coeffs = COEFFS_2D[:, :3].copy()
    poly = poly_class(coeffs, EXPONENTS)
    d_dx3 = poly.get_partial_derivative(3)
    assert d_dx3.num_polynomials == 3

    x = random_points(4)
    x1, x2, _ = x.T
    expected_dx3 = np.stack([x1**2, x1 * x2], axis=-1) @ coeffs[2:]
    np.testing.assert_allclose(d_dx3.eval(x), expected_dx3, rtol=1e-12)

    # Zero partial derivative preserves column count k
    const_poly = poly_class([[1.0, 2.0, 3.0]], [[0, 0]], rectify_input=True)
    zero_deriv = const_poly.get_partial_derivative(1)
    assert zero_deriv.num_polynomials == 3
    np.testing.assert_array_equal(
        zero_deriv.eval([5.0, 6.0], rectify_input=True), [0.0, 0.0, 0.0]
    )

    # Pickle and deepcopy preserve multi-polynomial evaluation
    restored = pickle.loads(pickle.dumps(poly))
    copied = copy.deepcopy(poly)
    np.testing.assert_allclose(restored.eval(x), poly.eval(x), rtol=1e-12)
    np.testing.assert_allclose(copied.eval(x), poly.eval(x), rtol=1e-12)


def test_invalid_2d_coefficient_shapes():
    with pytest.raises(ValueError):
        MultivarPolynomial(np.zeros((4, 0), dtype=np.float64), EXPONENTS)
    with pytest.raises(ValueError):
        MultivarPolynomial(np.zeros((4, 2, 1), dtype=np.float64), EXPONENTS)
    with pytest.raises(ValueError):
        MultivarPolynomial(
            np.zeros((4, 2, 1), dtype=np.float64), EXPONENTS, rectify_input=True
        )
    with pytest.raises(ValueError):
        MultivarPolynomial(np.zeros((0, 2), dtype=np.float64), EXPONENTS)


@pytest.mark.parametrize("k", [1, 3])
def test_num_polynomials_not_pickled(backend, k):
    # polynomials pickled by versions without this attribute must stay usable
    _, poly_class = backend
    poly = poly_class(COEFFS_2D[:, :k].copy(), EXPONENTS)
    _, slots = poly.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[2]
    assert "coefficients" in slots
    assert "num_polynomials" not in slots
    assert pickle.loads(pickle.dumps(poly)).num_polynomials == k


@pytest.mark.parametrize("shape", [(4,), (1, 4), (2, 2), (4, 1), (1, 4, 1)])
def test_rectify_single_polynomial_of_any_shape(backend, shape):
    _, poly_class = backend
    x = random_points(3)
    expected = expected_values(x, COEFFS_2D[:, 0])
    coeffs = COEFFS_2D[:, 0].reshape(shape).tolist()

    poly = poly_class(coeffs, EXPONENTS, rectify_input=True)
    assert poly.coefficients.shape == (4, 1)
    np.testing.assert_allclose(poly.eval(x), expected, rtol=1e-12)

    changed = poly_class(COEFFS_2D.copy(), EXPONENTS).change_coefficients(
        coeffs, rectify_input=True
    )
    assert changed.num_polynomials == 1
    np.testing.assert_allclose(changed.eval(x), expected, rtol=1e-12)


@pytest.mark.parametrize("rectify_input", [False, True])
def test_transposed_coefficients_are_rejected(rectify_input):
    coeffs = COEFFS_2D[:, :2].T.copy()
    match = r"expected 4 coefficients per polynomial .*got shape \[2, 4\]"
    with pytest.raises(ValueError, match=match):
        MultivarPolynomial(coeffs, EXPONENTS, rectify_input=rectify_input)
    poly = MultivarPolynomial(COEFFS_2D.copy(), EXPONENTS)
    with pytest.raises(ValueError, match=match):
        poly.change_coefficients(coeffs, rectify_input=rectify_input)


@pytest.mark.parametrize("in_place", [False, True])
def test_change_coefficients_in_place(backend, in_place):
    _, poly_class = backend
    poly = poly_class(COEFFS_2D[:, :1].copy(), EXPONENTS)
    x = random_points(3)
    original_values = poly.eval(x)
    for k in (3, 2, 1):
        changed = poly.change_coefficients(COEFFS_2D[:, :k].copy(), in_place=in_place)
        assert (changed is poly) == in_place
        assert changed.num_polynomials == k
        expected = expected_values(x, COEFFS_2D[:, :k])
        np.testing.assert_allclose(
            changed.eval(x), expected[:, 0] if k == 1 else expected, rtol=1e-12
        )
        if not in_place:
            assert poly.num_polynomials == 1
            np.testing.assert_array_equal(poly.eval(x), original_values)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_coefficients_replaced_during_evaluation(backend, dtype):
    # e.g. by another thread. Must not mix the old and the new amount of polynomials:
    # the compiled functions would write out of bounds
    _, poly_class = backend

    class Concurrent(poly_class):
        replacement = None

        @property
        def coefficients(self):
            current = self._current
            if self.replacement is not None:
                self._current = self.replacement
            return current

        @coefficients.setter
        def coefficients(self, value):
            self._current = value

    x = random_points(5, dtype)
    old, new = COEFFS_2D[:, :2].copy(), COEFFS_2D[:, :3].copy()
    poly = Concurrent(old, EXPONENTS)
    evaluate = poly.eval if dtype is np.float64 else poly.eval_complex
    for points in (x, x[0]):
        poly.coefficients = old
        poly.replacement = new
        expected = expected_values(x, old)
        np.testing.assert_allclose(
            evaluate(points), expected if points is x else expected[0], rtol=1e-12
        )
        assert poly.num_polynomials == 3
        poly.replacement = None


@pytest.mark.parametrize("shape", [(4,), (1, 4), (4, 1)])
def test_assign_coefficients_of_single_polynomial(backend, shape):
    _, poly_class = backend
    poly = poly_class(COEFFS_2D.copy(), EXPONENTS)
    poly.coefficients = COEFFS_2D[:, 0].reshape(shape)
    assert poly.num_polynomials == 1
    x = random_points(3)
    expected = expected_values(x, COEFFS_2D[:, 0])
    np.testing.assert_allclose(poly.eval(x), expected, rtol=1e-12)
    np.testing.assert_allclose(poly.eval(x[0]), expected[0], rtol=1e-12)
    np.testing.assert_allclose(
        poly.eval_complex(x.astype(np.complex128)), expected, rtol=1e-12
    )


def test_assign_invalid_coefficients(backend):
    _, poly_class = backend
    poly = poly_class(COEFFS_2D.copy(), EXPONENTS)
    x = random_points(3)
    for shape in ((2, 4), (3, 1), (5,)):
        poly.coefficients = np.ones(shape)
        for points in (x, x[0]):
            with pytest.raises(ValueError):
                poly.eval(points)
            with pytest.raises(ValueError):
                poly.eval_complex(points.astype(np.complex128))


@pytest.mark.parametrize(
    "poly_class, k, expected",
    [
        (MultivarPolynomial, 1, "[#ops=4] p(x) = 1.0 x_1^1 x_2^0 + 2.0 x_1^1 x_2^2"),
        (
            MultivarPolynomial,
            2,
            "[#ops=4] p(x) = [1.0 x_1^1 x_2^0 + 2.0 x_1^1 x_2^2, 4.0 x_1^1 x_2^0 + 5.0 x_1^1 x_2^2]",
        ),
        (HornerMultivarPolynomial, 1, "[#ops=3] p(x) = x_1 (x_2^2 (2.0) + 1.0)"),
        (
            HornerMultivarPolynomial,
            2,
            "[#ops=3] p(x) = [x_1 (x_2^2 (2.0) + 1.0), x_1 (x_2^2 (5.0) + 4.0)]",
        ),
    ],
)
def test_string_representation(poly_class, k, expected, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    coeffs, exponents = [[1.0, 4.0], [2.0, 5.0]], [[1, 0], [1, 2]]
    poly = poly_class(
        np.array(coeffs)[:, :k],
        exponents,
        rectify_input=True,
        compute_representation=True,
    )
    assert str(poly) == expected
