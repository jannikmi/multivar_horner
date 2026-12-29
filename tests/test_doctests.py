import doctest
import inspect
import io

import pytest

import multivar_horner

PUBLIC_CLASSES = [
    getattr(multivar_horner, name)
    for name in multivar_horner.__all__
    if inspect.isclass(getattr(multivar_horner, name))
]


def test_public_classes_discovered():
    assert PUBLIC_CLASSES


@pytest.mark.parametrize("cls", PUBLIC_CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("hide_compiler", [False, True], ids=["default", "no_compiler"])
def test_public_class_docstring_examples(cls, hide_compiler, monkeypatch, tmp_path):
    if hide_compiler:
        monkeypatch.setenv("PATH", "")
        monkeypatch.setenv("MULTIVAR_HORNER_CACHE_DIR", str(tmp_path))

    assert cls.__doc__ is not None, f"{cls.__name__} is missing a docstring"
    parser = doctest.DocTestParser()
    test = parser.get_doctest(cls.__doc__, {}, cls.__name__, None, 0)
    assert test.examples, f"{cls.__name__} docstring has no doctest examples"

    output = io.StringIO()
    runner = doctest.DocTestRunner()
    result = runner.run(test, out=output.write)
    assert result.attempted > 0
    assert result.failed == 0, output.getvalue()
