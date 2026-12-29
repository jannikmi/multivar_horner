import copy
import subprocess
import sys

import numpy as np
import pytest

from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)
from multivar_horner.c_evaluation import (
    COMPILED_C_ENDING,
    compile_c_file,
    get_compiler,
)
from multivar_horner.classes import horner_poly

COEFFICIENTS = [5.0, 1.0, 2.0, 3.0]
EXPONENTS = [[0, 0, 0], [3, 1, 0], [2, 0, 1], [1, 1, 1]]


def expected_values(x):
    x1, x2, x3 = x.T
    return 5 + x1**3 * x2 + 2 * x1**2 * x3 + 3 * x1 * x2 * x3


def random_points(num_points, dtype=np.float64):
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, size=(num_points, 3)).astype(dtype)
    if dtype is np.complex128:
        x += 1j * rng.uniform(-2, 2, size=x.shape)
    return x


@pytest.fixture(params=["canonical", "c", "recipe", "optimal"])
def poly(request, monkeypatch, tmp_path):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    if request.param == "recipe":
        # no compiler available
        monkeypatch.setenv("PATH", str(tmp_path))
    poly_class = {
        "canonical": MultivarPolynomial,
        "optimal": HornerMultivarPolynomialOpt,
    }.get(request.param, HornerMultivarPolynomial)
    poly = poly_class(COEFFICIENTS, EXPONENTS, rectify_input=True)
    if request.param in ("c", "recipe"):
        assert poly.use_c_eval == (request.param == "c")
    return poly


@pytest.mark.parametrize("num_points", [0, 1, 3, 100])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_multiple_points(poly, num_points, dtype):
    x = random_points(num_points, dtype)
    x_before = x.copy()
    evaluate = poly.eval if dtype is np.float64 else poly.eval_complex
    values = evaluate(x)
    assert values.shape == (num_points,)
    assert values.dtype == dtype
    np.testing.assert_allclose(values, expected_values(x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(values, [evaluate(p) for p in x], rtol=1e-14)
    # neither the input nor the coefficients are being modified
    np.testing.assert_array_equal(x, x_before)
    np.testing.assert_array_equal(poly.coefficients.flatten(), COEFFICIENTS)


@pytest.mark.parametrize(
    "view",
    [np.asfortranarray, lambda x: x[::-2], lambda x: np.repeat(x, 2, axis=1)[:, ::2]],
    ids=["fortran", "rows", "columns"],
)
def test_memory_layouts(poly, view):
    x = view(random_points(10))
    np.testing.assert_allclose(poly(x), expected_values(x), rtol=1e-12, atol=1e-12)


def read_only(x):
    x = x.copy()
    x.flags.writeable = False
    return x


def unaligned(x):
    buffer = np.zeros(x.nbytes + 1, dtype=np.uint8)
    view = buffer[1:].view(x.dtype).reshape(x.shape)
    view[:] = x
    return view


@pytest.mark.parametrize(
    "convert",
    [read_only, unaligned, lambda x: x.astype(x.dtype.newbyteorder())],
    ids=["read-only", "unaligned", "byte-order"],
)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_unusual_arrays(poly, convert, dtype):
    x = random_points(4, dtype)
    evaluate = poly.eval if dtype is np.float64 else poly.eval_complex
    for points in (x, x[0]):
        np.testing.assert_allclose(
            evaluate(convert(points)), evaluate(points), rtol=1e-14
        )


def test_c_code_compiles_with_old_standard(tmp_path, monkeypatch):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    poly = HornerMultivarPolynomial(
        COEFFICIENTS, EXPONENTS, rectify_input=True, store_c_instr=True
    )
    # the default of older compilers
    subprocess.run(
        [get_compiler(), "-std=gnu89", "-fsyntax-only", str(poly.c_file)], check=True
    )


def test_wrong_number_of_coefficients(tmp_path, monkeypatch):
    monkeypatch.setattr(horner_poly, "PATH2CACHE", tmp_path)
    poly = HornerMultivarPolynomial(
        COEFFICIENTS, EXPONENTS, rectify_input=True, store_c_instr=True
    )
    poly.coefficients = np.ones((2, 1))
    with pytest.raises(ValueError, match="expected 4 coefficients"):
        poly(random_points(3))


def test_c_functions_of_other_libraries_are_not_called(tmp_path):
    source = tmp_path / "foreign.c"
    source.write_text(
        "double eval(double *x, double *c) {return 42.0;}\n"
        "void eval_factors(const double *x, double *f) {}\n"
        "double eval_tree(const double *f, double *c) {return 42.0;}\n"
    )
    library = tmp_path / f"foreign{COMPILED_C_ENDING}"
    compile_c_file(get_compiler(), source, library)
    # use another process, since the library is being loaded globally
    script = f"""
import ctypes
from pathlib import Path
import numpy as np
from multivar_horner import HornerMultivarPolynomial
from multivar_horner.classes import horner_poly
horner_poly.PATH2CACHE = Path({str(tmp_path)!r})
ctypes.CDLL({str(library)!r}, mode=ctypes.RTLD_GLOBAL)
poly = HornerMultivarPolynomial({COEFFICIENTS}, {EXPONENTS}, rectify_input=True)
assert poly.use_c_eval
x = np.array([[-2.0, 3.0, 1.0], [1.0, 1.0, 1.0]])
assert poly(x).tolist() == [-29.0, 11.0], poly(x)
assert poly(x[0]) == -29.0
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_rectify_input(poly):
    values = poly([[-2, 3, 1], [1, 1, 1]], rectify_input=True)
    np.testing.assert_allclose(values, [-29.0, 11.0])


def test_changed_and_copied_polynomials(poly):
    x = random_points(5)
    poly(x)
    changed = poly.change_coefficients([10.0, 2.0, 4.0, 6.0], rectify_input=True)
    np.testing.assert_allclose(changed(x), 2 * expected_values(x), rtol=1e-12)
    np.testing.assert_allclose(copy.deepcopy(poly)(x), poly(x))


@pytest.mark.parametrize("shape", [(), (2, 2), (3, 4), (0,), (1, 2, 3)])
def test_invalid_shapes(poly, shape):
    with pytest.raises(ValueError):
        poly(np.zeros(shape))
    with pytest.raises(ValueError):
        poly.eval_complex(np.zeros(shape, dtype=np.complex128))


def test_invalid_dtype(poly):
    with pytest.raises(TypeError):
        poly(np.zeros((2, 3), dtype=np.float32))
    with pytest.raises(TypeError):
        poly.eval_complex(np.zeros((2, 3)))
