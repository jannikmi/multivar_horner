"""runs the conversions of the documentation and compares the values with those of the original libraries"""

import re
from pathlib import Path

import numpy as np
import pytest

DOCS_PATH = Path(__file__).parents[1] / "docs" / "1_usage.rst"
CODE_BLOCK = re.compile(
    r"^\.\. code-block:: python\n\n((?:(?:    .*)?\n)+)", re.MULTILINE
)


def run_documented_conversion(library: str) -> dict:
    """:return: the variables defined by the code of the documentation section of the library"""
    if not DOCS_PATH.exists():
        pytest.skip("the documentation is not part of this installation")
    heading = f"\n{library}\n{'^' * len(library)}\n"
    # ends at the next subsection or at the label of the next section
    section = re.split(r"\n\^\^\^|\n\.\. _", DOCS_PATH.read_text().split(heading)[1])[0]
    (block,) = CODE_BLOCK.findall(section)
    namespace: dict = {}
    exec("\n".join(line[4:] for line in block.splitlines()), namespace)  # noqa: S102 runs the example of the documentation
    return namespace


def query_points(dim: int) -> np.ndarray:
    return np.random.default_rng(1).uniform(-2, 2, size=(20, dim))


def test_sympy_conversion():
    sympy = pytest.importorskip("sympy")
    namespace = run_documented_conversion("SymPy")
    variables = [namespace[name] for name in "xyz"]
    original = sympy.lambdify(variables, namespace["expression"], "numpy")
    points = query_points(3)
    np.testing.assert_allclose(namespace["polynomial"](points), original(*points.T))


def test_numpy_conversion():
    namespace = run_documented_conversion("NumPy")
    points = query_points(2)
    expected = np.polynomial.polynomial.polyval2d(*points.T, namespace["c"])
    np.testing.assert_allclose(namespace["polynomial"](points), expected)


def test_scikit_learn_conversion():
    pytest.importorskip("sklearn")
    namespace = run_documented_conversion("scikit-learn")
    features, model = namespace["features"], namespace["model"]
    points = query_points(2)
    expected = model.predict(features.transform(points))
    np.testing.assert_allclose(namespace["polynomial"](points), expected, atol=1e-12)
