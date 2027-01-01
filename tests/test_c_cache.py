import subprocess

import numpy as np
import pytest

from multivar_horner import HornerMultivarPolynomial, c_evaluation
from multivar_horner.cache import CACHE_DIR_ENV
from multivar_horner.classes import horner_poly


@pytest.mark.parametrize("source_only", [False, True], ids=["compiled", "source"])
@pytest.mark.parametrize(
    "args, ops, value",
    [
        (([2.0, 3.0], [[0], [2]]), 2, 50.0),
        (([3.0], [[0]]), 0, 3.0),
    ],
    ids=["quadratic", "constant"],
)
def test_c_cache_restores_num_ops(args, ops, value, source_only, monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    fresh = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert fresh.num_ops == ops
    if source_only:
        fresh.c_file_compiled.unlink()
    else:
        monkeypatch.setenv("PATH", str(tmp_path))

    def unexpected_factorisation(self):
        pytest.fail("cached C instructions should not require factorisation")

    monkeypatch.setattr(
        HornerMultivarPolynomial, "_compute_factorisation", unexpected_factorisation
    )
    reused = HornerMultivarPolynomial(*args, rectify_input=True)
    assert reused._use_c_eval
    assert reused.num_ops == ops
    assert reused(np.array([4.0])) == value


def test_native_cache_recovers_missing_num_ops(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    args = ([2.0, 3.0], [[0], [2]])
    fresh = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    fresh.c_file.unlink()

    monkeypatch.setenv("PATH", str(tmp_path))
    reused = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert reused.num_ops == fresh.num_ops > 0
    assert reused(np.array([4.0])) == 50.0


def test_unwritable_c_source_only_blocks_new_compilation(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    args = ([2.0, 3.0], [[0], [2]])
    fresh = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    # A directory at the source path prevents replacement even when running as root.
    fresh.c_file.unlink()
    fresh.c_file.mkdir()
    reused = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert reused.num_ops == fresh.num_ops > 0

    fresh.c_file_compiled.unlink()
    with pytest.raises(OSError):
        HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)


def test_native_cache_ignores_foreign_libraries(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    poly = HornerMultivarPolynomial(
        [2.0, 3.0], [[0], [2]], rectify_input=True, store_numpy_recipe=True
    )
    native = poly.c_file_compiled
    with monkeypatch.context() as patch:
        patch.setattr(c_evaluation.platform, "machine", lambda: "foreign-architecture")
        foreign = poly.c_file_compiled
        foreign.write_bytes(b"incompatible foreign library")
    assert native != foreign
    poly._compile_c_file()
    assert poly._eval_c(np.array([4.0])) == 50.0
    assert foreign.read_bytes() == b"incompatible foreign library"
    # A second instance can reuse the native cache without a compiler.
    monkeypatch.setattr(horner_poly, "get_compiler", lambda: pytest.fail("cache miss"))
    reused = HornerMultivarPolynomial([2.0, 3.0], [[0], [2]], rectify_input=True)
    assert reused._use_c_eval
    assert reused(np.array([4.0])) == 50.0


@pytest.mark.parametrize(
    "system,machine", [("Darwin", "arm64"), ("Darwin", "x86_64"), ("Linux", "aarch64")]
)
def test_compiler_targets_process_architecture(system, machine, monkeypatch, tmp_path):
    monkeypatch.setattr(c_evaluation.platform, "system", lambda: system)
    monkeypatch.setattr(c_evaluation.platform, "machine", lambda: machine)

    def compile_stub(cmd, **kwargs):
        assert kwargs["check"]
        if system == "Darwin":
            assert cmd[-2:] == ["-arch", machine]
        else:
            assert "-arch" not in cmd
        from pathlib import Path

        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"compiled")

    monkeypatch.setattr(c_evaluation.subprocess, "run", compile_stub)
    output = tmp_path / "evaluation.so"
    c_evaluation.compile_c_file("cc", tmp_path / "evaluation.c", output)
    assert output.read_bytes() == b"compiled"


def test_another_compiler_has_already_published_and_loaded_the_library(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path))
    args = ([2.0, 3.0], [[0], [2]])
    x = np.array([4.0])
    first = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert first(x) == 50.0
    assert first._use_c_eval

    # A second process passed the cache check before the first one published its library.
    c_evaluation.compile_c_file(
        c_evaluation.get_compiler(), first.c_file, first.c_file_compiled
    )
    second = HornerMultivarPolynomial(*args, rectify_input=True, store_c_instr=True)
    assert second(x) == first(x) == 50.0
    assert second._use_c_eval
    assert set(tmp_path.iterdir()) == {first.c_file, first.c_file_compiled}


def test_directory_in_place_of_library_is_not_a_cache_hit(tmp_path):
    source = tmp_path / "evaluation.c"
    source.write_text("int example(void) {return 42;}")
    output = tmp_path / f"library{c_evaluation.COMPILED_C_ENDING}"
    output.mkdir()
    with pytest.raises(OSError):
        c_evaluation.compile_c_file(c_evaluation.get_compiler(), source, output)
    assert set(tmp_path.iterdir()) == {source, output}


def test_compiler_failure_does_not_publish_partial_library(monkeypatch, tmp_path):
    def fail(cmd, **kwargs):
        from pathlib import Path

        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"partial")
        raise subprocess.CalledProcessError(1, cmd, stderr="unsupported architecture")

    monkeypatch.setattr(c_evaluation.subprocess, "run", fail)
    output = tmp_path / "evaluation.so"
    with pytest.raises(ValueError, match="unsupported architecture"):
        c_evaluation.compile_c_file("cc", tmp_path / "evaluation.c", output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
