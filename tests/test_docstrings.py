"""run the examples in the docstrings of all public classes"""

import doctest
import inspect

import pytest

import multivar_horner

PUBLIC_CLASSES = [
    obj
    for obj in (getattr(multivar_horner, name) for name in multivar_horner.__all__)
    if inspect.isclass(obj)
]


@pytest.mark.parametrize("cls", PUBLIC_CLASSES, ids=lambda cls: cls.__name__)
def test_docstring_examples(cls):
    # NOTE: empty globals: the examples have to import everything they use
    tests = doctest.DocTestFinder(recurse=False).find(cls, cls.__name__, globs={})
    assert tests and tests[0].examples, f"{cls.__name__} has no example"
    runner = doctest.DocTestRunner()
    for test in tests:
        runner.run(test)
    assert runner.failures == 0, "see the captured output"
