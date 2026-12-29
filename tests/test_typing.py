import inspect
from pathlib import Path

import numpy as np
import pytest

import multivar_horner
from multivar_horner import (
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
    MultivarPolynomial,
)

POLY_CLASSES = [
    MultivarPolynomial,
    HornerMultivarPolynomial,
    HornerMultivarPolynomialOpt,
]


def test_py_typed_marker_exists():
    marker = Path(multivar_horner.__file__).parent / "py.typed"
    assert marker.is_file()


@pytest.mark.parametrize("cls", POLY_CLASSES, ids=lambda cls: cls.__name__)
def test_call_signature_matches_eval(cls):
    call_sig = inspect.signature(cls.__call__)
    eval_sig = inspect.signature(cls.eval)
    assert list(call_sig.parameters) == list(eval_sig.parameters)
    for name, param in call_sig.parameters.items():
        eval_param = eval_sig.parameters[name]
        assert param.kind == eval_param.kind
        assert param.default == eval_param.default
        assert param.annotation == eval_param.annotation
    assert call_sig.return_annotation == eval_sig.return_annotation


@pytest.mark.parametrize("cls", POLY_CLASSES, ids=lambda cls: cls.__name__)
def test_call_accepts_eval_arguments_and_rejects_unknown(cls):
    poly = cls([5.0, 1.0], [[0, 0], [3, 1]])
    x = np.array([2.0, 1.0], dtype=np.float64)
    assert poly(x) == 13.0
    assert poly([2.0, 1.0]) == 13.0
    assert poly(x=x, rectify_input=False) == 13.0
    with pytest.raises(TypeError, match="positional"):
        poly(x, True)
    with pytest.raises(TypeError, match="unknown"):
        poly(x, unknown=True)


@pytest.mark.parametrize("cls", POLY_CLASSES, ids=lambda cls: cls.__name__)
def test_init_parameters_are_annotated(cls):
    init_sig = inspect.signature(cls.__init__)
    assert init_sig.parameters["coefficients"].annotation is not inspect.Parameter.empty
    assert init_sig.parameters["exponents"].annotation is not inspect.Parameter.empty
